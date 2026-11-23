#!/usr/bin/env python3
"""Build a native_trellis export from one run's tensors with some modules taken from another.

For ablations.  Two whole-model runs that differ in several settings cannot say which setting did
what; grafting one run's module onto the other's isolates it without re-quantizing anything.

    python -m nariq.tools.graft BASE OTHER OUT --take lm_head

`--take` names export module keys (as in `quantization_config.modules`, plus `lm_head` for a head);
their tensors and records come from OTHER, everything else from BASE.  Any plain tensor BASE holds for
a grafted module (an uncoded `lm_head.weight`, say) is dropped, since the coded parts replace it.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def load_index(d: Path) -> dict:
    return json.loads((d / "model.safetensors.index.json").read_text())["weight_map"]


def main(argv=None):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base", type=Path)
    ap.add_argument("other", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--take", nargs="+", required=True)
    ap.add_argument("--shard-gib", type=float, default=4.0)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    base_cfg = json.loads((args.base / "config.json").read_text())
    other_cfg = json.loads((args.other / "config.json").read_text())
    take = set(args.take)

    def belongs(name: str) -> str | None:
        """The grafted key a tensor belongs to, or None."""
        for key in take:
            if name.endswith(f"{key}.weight") or f"{key}." in name or name.startswith(f"{key}."):
                return key
        return None

    plan = []
    for d, index, want in ((args.base, load_index(args.base), False), (args.other, load_index(args.other), True)):
        for name, file in index.items():
            if (belongs(name) is not None) == want:
                plan.append((name, d, file))
    by_file: dict[tuple, list[str]] = {}
    for name, d, file in plan:
        by_file.setdefault((d, file), []).append(name)

    shard, used, parts, written = {}, 0, [], {}

    def flush():
        nonlocal shard, used
        if not shard:
            return
        part = args.out / f"shard-{len(parts) + 1:05d}.safetensors"
        save_file(shard, str(part), metadata={"format": "pt"})
        parts.append(part)
        for n in shard:
            written[n] = part.name
        shard, used = {}, 0

    for (d, file), names in sorted(by_file.items(), key=lambda kv: (str(kv[0][0]), kv[0][1])):
        with safe_open(d / file, framework="pt") as f:
            for name in names:
                t = f.get_tensor(name).contiguous()
                shard[name] = t
                used += t.numel() * t.element_size()
                if used >= args.shard_gib * (1 << 30):
                    flush()
    flush()
    total = len(parts)
    rename = {}
    for i, part in enumerate(parts, start=1):
        new = f"model-{i:05d}-of-{total:05d}.safetensors"
        part.rename(args.out / new)
        rename[part.name] = new
    (args.out / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": 0}, "weight_map": {n: rename[f] for n, f in written.items()}}, indent=1))

    cfg = dict(base_cfg)
    q = dict(base_cfg["quantization_config"])
    q["modules"] = dict(q["modules"])
    oq = other_cfg["quantization_config"]
    for key in take:
        if key in oq.get("modules", {}):
            q["modules"][key] = oq["modules"][key]
        else:
            q["modules"].pop(key, None)
        if key == "lm_head" and "lm_head" in oq:
            q["lm_head"] = oq["lm_head"]
    q["grafted"] = {"from": str(args.other), "modules": sorted(take)}
    cfg["quantization_config"] = q
    (args.out / "config.json").write_text(json.dumps(cfg, indent=2))
    for extra in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
                  "special_tokens_map.json", "generation_config.json", "chat_template.jinja"):
        if (args.base / extra).exists():
            shutil.copy2(args.base / extra, args.out / extra)
    print(f"{args.out}: {len(written)} tensors in {total} shards, "
          f"{sorted(take)} from {args.other.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
