#!/usr/bin/env python3
"""Check a NariQ GGUF against the encoder that produced it, module by module.

Takes a `native_trellis` export directory, the GGUF `convert_hf_to_gguf.py` made from it, and the dense
GGUF that the fork's own `nariq/decode_reference.py` decoded from that, and asserts

    bf16(our reconstruction, gathered as the converter gathered it) == the fork's decoded weight

for every coded module.  This closes the loop the unit tests cannot: it covers the converter's own work
(the V-head `trellis_pin` / `trellis_pout` gathers it adds, the tensor renaming, the descriptors) and
the fork's decoder reading the file from disk.

    python -m nariq.tools.roundtrip_check EXPORT_DIR CODED.gguf DENSE.gguf [--modules 8]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
GGUF_PY = Path(os.environ.get("NARIQ_GGUF_PY", "/mnt/ssd/git/nari-llama.cpp/gguf-py"))
if GGUF_PY.exists():
    sys.path.insert(0, str(GGUF_PY))

import gguf                                     # noqa: E402
from safetensors import safe_open               # noqa: E402

from nariq import encode as E                   # noqa: E402

# GGUF name -> the HF leaf it came from, for the Qwen3.5 dense conversion
LEAF = {"ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj",
        "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj",
        "attn_output": "self_attn.o_proj", "ssm_alpha": "linear_attn.in_proj_a",
        "ssm_beta": "linear_attn.in_proj_b", "attn_qkv": "linear_attn.in_proj_qkv",
        "attn_gate": "linear_attn.in_proj_z", "ssm_out": "linear_attn.out_proj"}
PREFIXES = ("model.language_model.", "language_model.model.", "language_model.", "model.")


def export_key(gguf_name: str) -> str | None:
    """The export's module key of a coded GGUF tensor, e.g. blk.3.ffn_gate.weight -> layers.3.mlp.gate_proj."""
    parts = gguf_name.split(".")
    if parts[0] == "blk" and len(parts) == 4 and parts[2] in LEAF:
        return f"layers.{parts[1]}.{LEAF[parts[2]]}"
    if gguf_name == "token_embd.weight":
        return "embed_tokens"
    return None


def load_coded(export: Path, index: dict, records: dict, key: str) -> E.Coded:
    parts = {}
    for part in ("trellis", "block_scale", "su", "sv", "row_scale"):
        for prefix in (*PREFIXES, ""):
            name = f"{prefix}{key}.{part}"
            if name in index:
                with safe_open(export / index[name], framework="np") as f:
                    parts[part] = f.get_tensor(name)
                break
        else:
            raise KeyError(f"{key}.{part} is not in the export")
    rec = records[key]
    return E.Coded(bits=rec["bits"], k=parts["su"].size, n=parts["sv"].size, trellis=parts["trellis"],
                   block_scale=parts["block_scale"], su=parts["su"], sv=parts["sv"],
                   row_scale=parts["row_scale"], record=rec)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("export", type=Path)
    ap.add_argument("coded", type=Path)
    ap.add_argument("dense", type=Path, nargs="?", default=None,
                    help="a dense decode from the fork's decode_reference.py; omit with --oracle")
    ap.add_argument("--oracle", action="store_true",
                    help="decode the coded GGUF in-process with the fork's ggml_trellis_dequantize "
                         "instead of reading a dense file (no 55 GiB intermediate for a 27B model)")
    ap.add_argument("--modules", type=int, default=0, help="check only this many (0 = all)")
    ap.add_argument("--skip-embed", action="store_true",
                    help="skip token_embd and any banded head: 1.27e9 weights each, minutes per pass, "
                         "and no coverage the block modules do not already give")
    args = ap.parse_args(argv)

    index = json.loads((args.export / "model.safetensors.index.json").read_text())["weight_map"]
    records = json.loads((args.export / "config.json").read_text())["quantization_config"]["modules"]
    coded = {t.name: t for t in gguf.GGUFReader(args.coded).tensors}
    if args.oracle:
        from nariq.oracle import Oracle
        from nariq import format as F
        oracle, fields = Oracle(), gguf.GGUFReader(args.coded).fields
        dense = None
    else:
        if args.dense is None:
            raise SystemExit("give a dense GGUF or pass --oracle")
        dense = {t.name: t for t in gguf.GGUFReader(args.dense).tensors}
    trl = {getattr(gguf.GGMLQuantizationType, f"TRL{i}") for i in range(1, 7)}
    names = [n for n, t in coded.items() if t.tensor_type in trl]
    if args.skip_embed:
        names = [n for n in names if not n.startswith(("token_embd", "output.band"))]
    if args.modules:
        names = names[:args.modules]

    bad = skipped = 0
    for name in names:
        key = export_key(name)
        if key is None:
            print(f"{name:<34} SKIP (no export key; banded heads are not handled here)")
            skipped += 1
            continue
        w = E.reconstruct(load_coded(args.export, index, records, key))
        base = name[: -len(".weight")]
        pout, pin = coded.get(base + ".trellis_pout"), coded.get(base + ".trellis_pin")
        if pout is not None:
            w = w[np.asarray(pout.data, dtype=np.int64)]
        if pin is not None:
            w = w[:, np.argsort(np.asarray(pin.data, dtype=np.int64))]
        if dense is not None:
            want = dense[name].data.view(np.uint16)
            got = gguf.quants.quantize(np.ascontiguousarray(w),
                                       gguf.GGMLQuantizationType.BF16).view(np.uint16).reshape(want.shape)
            ok = np.array_equal(got, want)
        else:
            t = coded[name]
            k, n = (int(x) for x in t.shape)
            bits = int(t.tensor_type) - int(gguf.GGMLQuantizationType.TRL1) + 1
            desc = np.asarray(fields["trellis.desc." + base].contents(), dtype=np.int32)
            side = {s_: coded.get(f"{base}.trellis_{s_}") for s_ in
                    ("s16", "pre", "post", "pin", "pout")}
            want = oracle.dequantize(t.data, k, n, bits, side["s16"].data, side["pre"].data,
                                     side["post"].data, desc,
                                     None if side["pin"] is None else side["pin"].data,
                                     None if side["pout"] is None else side["pout"].data)
            ok = np.array_equal(want, w)         # both are f32 from the same code path
        bad += not ok
        print(f"{name:<34} {key:<36} pout={'y' if pout is not None else 'n'} "
              f"pin={'y' if pin is not None else 'n'}  {'match' if ok else 'MISMATCH'}")
    how = "exactly (f32)" if args.oracle else "in bf16"
    checked = len(names) - skipped
    print(f"\n{checked - bad}/{checked} checked coded tensors decode to our own reconstruction {how}"
          + (f", {skipped} skipped" if skipped else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
