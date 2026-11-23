"""Quantize a Hugging Face checkpoint into a `native_trellis` export.

The output is an ordinary HF directory whose coded linears are replaced by their NariQ parts
(`<module>.{trellis, block_scale, su, sv, row_scale}`) and whose `config.json` carries

    "quantization_config": {"quant_method": "native_trellis", "modules": {<key>: record, ...}}

which is what `convert_hf_to_gguf.py` in nari-llama.cpp dispatches on.  Every other tensor is copied
unchanged, so the converter's usual path writes it.

Nothing here is specific to one architecture beyond the list of module names to code and the plan that
assigns bits: `plan_for` builds one from a config, and `quantize_checkpoint` takes any plan.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import encode as E
from . import format as F

# The linears a Qwen3.5 dense model codes, as leaf names under `layers.<i>.`.  The published 3.0bpw file
# codes exactly these (48 linear-attention layers x 5 + 16 full-attention layers x 4 + 64 x 3 = 496
# coded block modules, which is its 513 side tensors less the embedding and the 16 lm_head bands).
QWEN35_LINEARS = ("linear_attn.in_proj_a", "linear_attn.in_proj_b", "linear_attn.in_proj_qkv",
                  "linear_attn.in_proj_z", "linear_attn.out_proj",
                  "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                  "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
PREFIXES = ("model.language_model.", "language_model.model.", "language_model.", "model.")
EMBED_KEY = "embed_tokens"
HEAD_KEY = "lm_head"        # an unbanded coded output head; the published file uses 16 frequency bands



def band_sizes(vocab: int, bands: int, unit: int = 128) -> list[int]:
    """Row counts of a banded head: `bands` nearly equal multiples of `unit` summing to `vocab`.

    The unit is what gives each band a usable row Hadamard (`default_block` of 15488 is 128, of 15616
    is 256).  The published 3.0bpw file's 16 bands over 248,320 tokens are exactly this: twelve of
    15,488 and four of 15,616, the larger ones every fourth band.
    """
    if vocab % unit:
        raise ValueError(f"a banded head needs a vocabulary that is a multiple of {unit}, got {vocab}")
    blocks, extra = divmod(vocab // unit, bands)
    if blocks < 1:
        raise ValueError(f"{bands} bands do not fit {vocab} tokens in units of {unit}")
    bigger = {(j + 1) * bands // extra - 1 for j in range(extra)} if extra else set()
    sizes = [unit * (blocks + (1 if i in bigger else 0)) for i in range(bands)]
    assert sum(sizes) == vocab, (sizes, vocab)
    return sizes


def band_bits(spec: str, bands: int) -> list[int]:
    """`"6,4,3,2"` -> one bitrate per band, the last value repeating (the published file's shape)."""
    given = [int(x) for x in str(spec).replace(" ", "").split(",") if x]
    if not given:
        raise ValueError("empty band bit spec")
    return (given + [given[-1]] * bands)[:bands]


@dataclass
class Plan:
    """Which modules to code, and how.  Keys are module names without the model prefix."""
    modules: dict[str, dict] = field(default_factory=dict)
    note: str = ""

    def record_key(self, name: str) -> str | None:
        """The plan key of a tensor name, or None when the tensor is not coded."""
        module = name.rsplit(".", 1)[0]
        for prefix in (*PREFIXES, ""):
            if module.startswith(prefix) and module[len(prefix):] in self.modules:
                return module[len(prefix):]
        return None


def plan_for(config: dict, bits: int = 3, embed_bits: int | None = None, layers: int | None = None,
             blocks: str = "default", head_bits: int | None = None) -> Plan:
    """A uniform-bitrate plan for a Qwen3.5 dense text config.

    `embed_bits` codes `embed_tokens` as well (no row transform, as FORMAT.md requires for a row
    lookup); None leaves it to the converter's usual path.

    `blocks` picks the Hadamard block rule: "default" takes the largest power of two dividing each
    dimension (capped at 4096, identity below 128), "release" copies the published file, which rotates
    the hidden dimension in blocks of 128 instead of 1024.  The default costs nothing at inference and
    measurably less error on the matrices whose row norms are heavy-tailed: at 3 bits,
    blk.0.linear_attn.out_proj goes 0.1559 -> 0.1348 relative and mlp.down_proj 0.1353 -> 0.1329, because
    a 128-wide row Hadamard cannot spread a 22x row-norm spread across a block scale that is global.
    """
    text = {**config, **config.get("text_config", {})}
    n_layer = int(layers if layers is not None else text["num_hidden_layers"])
    kinds = text.get("layer_types") or ["full_attention"] * n_layer
    plan = Plan(note=f"uniform {bits} bits" + (f", embedding {embed_bits} bits" if embed_bits else ""))
    for i in range(n_layer):
        linear = str(kinds[i]) == "linear_attention"
        for leaf in QWEN35_LINEARS:
            # the attention family depends on the layer type; the MLP is in every layer
            if leaf.startswith("linear_attn.") and not linear:
                continue
            if leaf.startswith("self_attn.") and linear:
                continue
            plan.modules[f"layers.{i}.{leaf}"] = {"bits": int(bits)}
    if embed_bits:
        plan.modules[EMBED_KEY] = {"bits": int(embed_bits), "rows_block": 0}
    if head_bits:
        plan.modules[HEAD_KEY] = {"bits": int(head_bits)}
    for rec in plan.modules.values():
        rec.setdefault("block_rule", blocks)
    return plan


def module_blocks(rec: dict, n: int, k: int) -> tuple[int, int]:
    """(rows_block, cols_block) of a module: the record's own values, else its block rule."""
    rule = E.release_block if rec.get("block_rule") == "release" else E.default_block
    return int(rec.get("rows_block", rule(n))), int(rec.get("cols_block", rule(k)))


def quantize_checkpoint(src: str | Path, dst: str | Path, plan: Plan, device: str | None = "cuda",
                        seed: int = 0, fill: float = 0.95, shard_bytes: int = 4 << 30,
                        verify: str = "sample", log=print, keep: tuple[str, ...] = ("language_model", "lm_head"),
                        config_patch: dict | None = None, imatrix: str | Path | None = None,
                        refit: str = "none", head_bands: int = 0, head_band_bits: str = "6,4,3,2",
                        vocab_order: str | Path | None = None, only_head: bool = False) -> dict:
    """Write a native_trellis export of `src` into `dst`.  Returns the run's statistics.

    `keep`: tensors whose name contains none of these substrings are dropped (the vision tower and the
    MTP block are not part of a NariQ text export).  `only_head` writes nothing but the head, for
    grafting one onto an existing run (`nariq.tools.graft`).
    """
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    from . import imatrix as IM

    src, dst = Path(src), Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    # `imstats`, not `stats`: the run's own statistics dict below owns that name
    imstats = IM.read(imatrix) if imatrix else {}
    if imatrix:
        log(f"imatrix: {len(imstats)} tensors from {imatrix}")
    config = json.loads((src / "config.json").read_text())
    index = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    names = [n for n in index if any(s in n for s in keep)]
    head_name = next((n for n in names if n.endswith("lm_head.weight")), None)
    if head_bands:
        if head_name is None:
            raise ValueError("a banded head was asked for but the checkpoint has no lm_head.weight")
        if vocab_order is None:
            raise ValueError("a banded head needs --vocab-order (nariq.tools.vocab_order)")
        names = [n for n in names if n != head_name]     # the bands replace it
    if only_head:
        if not head_bands:
            raise ValueError("--only-head is for a banded head; pass --head-bands too")
        names = []
        plan.modules.clear()
    stats = {"modules": 0, "coded_bytes": 0, "plain_bytes": 0, "errors": {}, "started": time.time()}

    # Shards are written as they fill, so a 27B run never holds the whole output in RAM; the HF
    # "-of-" names need the total, so they are given at the end by renaming.
    shard, shard_bytes_used, shard_i, written = {}, 0, 0, {}
    parts: list[Path] = []

    def flush():
        nonlocal shard, shard_bytes_used, shard_i
        if not shard:
            return
        shard_i += 1
        part = dst / f"shard-{shard_i:05d}.safetensors"
        save_file(shard, str(part), metadata={"format": "pt"})
        parts.append(part)
        for name in shard:
            written[name] = part.name
        shard = {}
        shard_bytes_used = 0

    def put(name: str, tensor):
        nonlocal shard_bytes_used
        shard[name] = tensor
        shard_bytes_used += tensor.numel() * tensor.element_size()
        if shard_bytes_used >= shard_bytes:
            flush()

    by_file: dict[str, list[str]] = {}
    for name in names:
        by_file.setdefault(index[name], []).append(name)

    for file in sorted(by_file):
        with safe_open(src / file, framework="pt") as f:
            for name in by_file[file]:
                key = plan.record_key(name)
                if key is None or not name.endswith(".weight"):
                    t = f.get_tensor(name)
                    put(name, t.contiguous())
                    stats["plain_bytes"] += t.numel() * t.element_size()
                    continue
                rec = plan.modules[key]
                w = f.get_tensor(name).float().numpy()
                n, k = w.shape
                rb, cb = module_blocks(rec, n, k)
                h = IM.for_module(imstats, key, k) if imstats else None
                coded = E.quantize_matrix(w, rec["bits"], rows_block=rb, cols_block=cb, seed=seed,
                                          fill=fill, device=device, verify=verify, refit=refit,
                                          importance=h)
                base = name[: -len(".weight")]
                for part, value in coded.tensors().items():
                    put(f"{base}.{part}", torch.from_numpy(np.ascontiguousarray(value)))
                plan.modules[key] = {**rec, **coded.record}
                stats["modules"] += 1
                stats["coded_bytes"] += coded.nbytes()
                stats["errors"][key] = round(coded.rel_error, 5)
                plan.modules[key]["imatrix"] = h is not None
                if h is not None:
                    stats.setdefault("weighted_errors", {})[key] = round(coded.weighted_error, 5)
                log(f"{key:<44} {coded.bits}b {w.shape} rows={coded.record['rows']:<8} "
                    f"cols={coded.record['cols']:<8} rel={coded.rel_error:.4f} clip={coded.clipped * 100:.3f}%"
                    + (f" weighted={coded.weighted_error:.4f}" if h is not None else " (no imatrix)"))
                del w, coded
    if head_bands:
        order = np.load(vocab_order).astype(np.int64)
        with safe_open(src / index[head_name], framework="pt") as f:
            head = f.get_tensor(head_name).float().numpy()
        n_rows, kk = head.shape
        if order.shape != (n_rows,) or not np.array_equal(np.sort(order), np.arange(n_rows)):
            raise ValueError(f"{vocab_order}: not a permutation of {n_rows} tokens")
        sizes = band_sizes(n_rows, head_bands)
        bits_per = band_bits(head_band_bits, head_bands)
        records, start = [], 0
        for b, (n_b, bits_b) in enumerate(zip(sizes, bits_per)):
            rows = order[start:start + n_b]
            coded = E.quantize_matrix(head[rows], bits_b, seed=seed, fill=fill, device=device,
                                      verify=verify, refit=refit)
            for part, value in coded.tensors().items():
                put(f"lm_head.band{b:02d}_{part}", torch.from_numpy(np.ascontiguousarray(value)))
            records.append({"key": f"lm_head.band{b:02d}", "n": int(n_b), "record": coded.record})
            stats["modules"] += 1
            stats["coded_bytes"] += coded.nbytes()
            stats["errors"][f"lm_head.band{b:02d}"] = round(coded.rel_error, 5)
            log(f"{'lm_head.band%02d' % b:<44} {bits_b}b ({n_b}, {kk}) rows={coded.record['rows']:<8} "
                f"cols={coded.record['cols']:<8} rel={coded.rel_error:.4f} clip={coded.clipped * 100:.3f}%")
            start += n_b
            del coded
        put("lm_head.vocab_order", torch.from_numpy(order.astype(np.int32)))
        del head

    flush()

    total = len(parts)
    rename = {}
    for i, part in enumerate(parts, start=1):
        fname = f"model-{i:05d}-of-{total:05d}.safetensors"
        os.replace(part, dst / fname)
        rename[part.name] = fname
    written = {name: rename[file] for name, file in written.items()}
    (dst / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": stats["coded_bytes"] + stats["plain_bytes"]}, "weight_map": written},
        indent=1))

    text = {**config, **config.get("text_config", {})}
    out_config = {k: v for k, v in text.items() if k not in ("vision_config", "text_config")}
    out_config["architectures"] = ["Qwen3_5TextModel"]       # a text-only export, no vision tower
    out_config["model_type"] = "qwen3_5_text"
    out_config.pop("mtp_num_hidden_layers", None)            # a native export carries no MTP block
    out_config["quantization_config"] = {"quant_method": "native_trellis", "version": 1,
                                         "produced_by": "nariq encoder (github: this repo, nariq/)",
                                         "modules": plan.modules}
    if head_bands:
        out_config["quantization_config"]["lm_head"] = {"vocab": int(n_rows), "bands": records}
    out_config.update(config_patch or {})
    (dst / "config.json").write_text(json.dumps(out_config, indent=2))
    for extra in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
                  "special_tokens_map.json", "generation_config.json", "chat_template.jinja",
                  "preprocessor_config.json"):
        if (src / extra).exists():
            shutil.copy2(src / extra, dst / extra)

    stats["elapsed"] = time.time() - stats["started"]
    stats["shards"] = total
    (dst / "nariq-export.json").write_text(json.dumps(stats, indent=2))
    log(f"{stats['modules']} coded modules, {stats['coded_bytes'] / 2**30:.2f} GiB coded + "
        f"{stats['plain_bytes'] / 2**30:.2f} GiB plain, {total} shards, {stats['elapsed'] / 60:.1f} min")
    return stats


def main(argv=None):
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("dst", type=Path)
    p.add_argument("--bits", type=int, default=3)
    p.add_argument("--embed-bits", type=int, default=None)
    p.add_argument("--head-bits", type=int, default=None,
                   help="code lm_head as one matrix (the published file bands it by token frequency)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fill", type=float, default=0.95,
                   help="grid occupancy: block_scale = rms / 36.9459 / fill. Swept on real weights; "
                        "0.9-0.95 is the flat optimum at 3 bits, 1.0 at 2 bits, and the difference "
                        "between them is under 0.5%% either way")
    p.add_argument("--blocks", default="default", choices=("default", "release"))
    p.add_argument("--imatrix", type=Path, default=None,
                   help="a llama-imatrix GGUF: weight each module's error by its input channels' "
                        "activation power, through the format's own `pre` scales")
    p.add_argument("--refit", default="none", choices=("none", "post", "su", "both"),
                   help="least-squares scale fine-tuning after the Viterbi")
    p.add_argument("--head-bands", type=int, default=0,
                   help="code lm_head as this many frequency bands (the published file uses 16)")
    p.add_argument("--head-band-bits", default="6,4,3,2",
                   help="bits per band, the last value repeating")
    p.add_argument("--only-head", action="store_true",
                   help="quantize nothing but the banded head, to graft onto an existing export")
    p.add_argument("--vocab-order", type=Path, default=None,
                   help="token ids in frequency order (nariq.tools.vocab_order)")
    p.add_argument("--plan", type=Path, default=None,
                   help="a bit allocation from nariq.tools.bit_plan: {\"modules\": {key: {\"bits\": n}}}")
    p.add_argument("--verify", default="sample", choices=("none", "sample", "full"))
    p.add_argument("--shard-gib", type=float, default=4.0)
    args = p.parse_args(argv)
    config = json.loads((args.src / "config.json").read_text())
    plan = plan_for(config, bits=args.bits, embed_bits=args.embed_bits, blocks=args.blocks,
                    head_bits=args.head_bits)
    if args.plan:
        chosen = json.loads(args.plan.read_text())["modules"]
        missing = set(plan.modules) ^ set(chosen)
        if missing:
            raise SystemExit(f"the plan covers different modules, e.g. {sorted(missing)[:3]}")
        for key, rec in chosen.items():
            plan.modules[key] = {**plan.modules[key], **rec}
        plan.note = f"allocated from {args.plan}"
    quantize_checkpoint(args.src, args.dst, plan, device=args.device, seed=args.seed, fill=args.fill,
                        verify=args.verify, shard_bytes=int(args.shard_gib * (1 << 30)),
                        imatrix=args.imatrix, refit=args.refit, head_bands=args.head_bands,
                        head_band_bits=args.head_band_bits, vocab_order=args.vocab_order,
                        only_head=args.only_head)


if __name__ == "__main__":
    main()
