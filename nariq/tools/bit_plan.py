#!/usr/bin/env python3
"""Allocate bits per module for a target average bitrate.

The loss a quantized module causes is, to second order, `tr(dW H dW^T)`; with the diagonal Hessian the
calibration gives, that is `sum_j h_j ||dW[:,j]||^2 = e_m^2 * S_m`, where `e_m` is the module's
activation-weighted relative error (what `nariq.export` records when it is given an imatrix) and

    S_m = sum_j h_j ||W_m[:,j]||^2

is its weighted energy, which this tool reads straight off the checkpoint.  A trellis quantizer's error
halves with each bit, so `e_m(b) = e_m(b0) * 2^(b0 - b)`, and minimising `sum_m e_m(b_m)^2 S_m` subject
to `sum_m k_m n_m b_m / 8 <= budget` gives, by the usual water-filling,

    b_m = b0 + log4( e_m(b0)^2 S_m / (k_m n_m) ) - log4(lambda)

with lambda chosen to hit the budget, then rounded into [bits_min, bits_max].  The rounding is done by
taking the fractional allocation and moving whole bits to wherever they buy the most, so the result
actually meets the budget instead of merely approximating it.

    python -m nariq.tools.bit_plan MODEL_DIR --imatrix I.gguf --errors EXPORT/nariq-export.json \\
        --target-bpw 3.0 --out plan.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from nariq import export as X     # noqa: E402
from nariq import imatrix as IM   # noqa: E402


def weighted_energy(model: Path, plan: X.Plan, imstats: dict) -> dict[str, dict]:
    """{module key: {"energy", "k", "n"}} -- S_m and the shape, read from the checkpoint."""
    from safetensors import safe_open

    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    by_file: dict[str, list[str]] = {}
    for name in index:
        if plan.record_key(name) is not None and name.endswith(".weight"):
            by_file.setdefault(index[name], []).append(name)
    out = {}
    for file in sorted(by_file):
        with safe_open(model / file, framework="pt") as f:
            for name in by_file[file]:
                key = plan.record_key(name)
                w = f.get_tensor(name).float().numpy()
                n, k = w.shape
                h = IM.for_module(imstats, key, k)
                col = (w.astype(np.float64) ** 2).sum(axis=0)
                energy = float((col * h).sum()) if h is not None else float(col.sum())
                out[key] = {"energy": energy, "k": int(k), "n": int(n), "imatrix": h is not None}
                print(f"{key:<44} k={k:<6} n={n:<7} S={energy:.6g}{'' if h is not None else '  (unweighted)'}")
    return out


def allocate(info: dict[str, dict], errors: dict[str, float], base_bits: float, target_bpw: float,
             bits_min: int = 2, bits_max: int = 6, fixed: dict[str, int] | None = None) -> dict[str, int]:
    """Bits per module for the target average, by water-filling then integer refinement."""
    fixed = fixed or {}
    keys = [k for k in info if k not in fixed]
    size = {k: info[k]["k"] * info[k]["n"] for k in info}
    total = sum(size.values())
    budget = target_bpw * total / 8.0
    budget -= sum(size[k] * fixed[k] / 8.0 for k in fixed)

    def gain(key: str, b: int) -> float:
        """The loss removed by taking module `key` from b to b+1 bits."""
        e = errors.get(key, 1.0) * 2.0 ** (base_bits - b)
        return (e ** 2 - (e / 2) ** 2) * info[key]["energy"]

    bits = {k: bits_min for k in keys}
    spent = sum(size[k] * bits_min / 8.0 for k in keys)
    # greedy by gain per byte, which is exactly the water-filling solution for this separable problem
    import heapq
    heap = [(-gain(k, bits_min) / (size[k] / 8.0), k) for k in keys]
    heapq.heapify(heap)
    while heap:
        neg, key = heapq.heappop(heap)
        if bits[key] >= bits_max:
            continue
        cost = size[key] / 8.0
        if spent + cost > budget:
            continue
        bits[key] += 1
        spent += cost
        if bits[key] < bits_max:
            heapq.heappush(heap, (-gain(key, bits[key]) / cost, key))
    return {**bits, **fixed}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=Path)
    ap.add_argument("--imatrix", type=Path, required=True)
    ap.add_argument("--errors", type=Path, required=True, help="nariq-export.json of a uniform run")
    ap.add_argument("--base-bits", type=float, default=3.0, help="the bitrate that run used")
    ap.add_argument("--target-bpw", type=float, default=3.0)
    ap.add_argument("--embed-bits", type=int, default=2)
    ap.add_argument("--head-bits", type=int, default=3)
    ap.add_argument("--bits-min", type=int, default=2)
    ap.add_argument("--bits-max", type=int, default=6)
    ap.add_argument("--energies", type=Path, default=None, help="cache file for S_m")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    config = json.loads((args.model / "config.json").read_text())
    plan = X.plan_for(config, bits=int(args.base_bits), embed_bits=args.embed_bits,
                      head_bits=args.head_bits)
    if args.energies and args.energies.exists():
        info = json.loads(args.energies.read_text())
    else:
        info = weighted_energy(args.model, plan, IM.read(args.imatrix))
        if args.energies:
            args.energies.write_text(json.dumps(info, indent=1))

    run = json.loads(args.errors.read_text())
    errors = run.get("weighted_errors") or run.get("errors") or {}
    fixed = {}
    if X.EMBED_KEY in info:
        fixed[X.EMBED_KEY] = args.embed_bits
    if X.HEAD_KEY in info:
        fixed[X.HEAD_KEY] = args.head_bits
    bits = allocate(info, errors, args.base_bits, args.target_bpw, args.bits_min, args.bits_max, fixed)

    size = {k: info[k]["k"] * info[k]["n"] for k in info}
    coded = sum(size[k] * bits[k] for k in bits) / 8.0
    plan_out = {"modules": {k: {"bits": int(b)} for k, b in bits.items()},
                "note": f"target {args.target_bpw} bpw from {args.errors}",
                "bpw": 8.0 * coded / sum(size.values()), "coded_bytes": coded}
    args.out.write_text(json.dumps(plan_out, indent=1))
    hist: dict[int, int] = {}
    for b in bits.values():
        hist[b] = hist.get(b, 0) + 1
    print(f"\n{len(bits)} modules, {plan_out['bpw']:.3f} bpw over coded weights, "
          f"{coded / 2 ** 30:.2f} GiB; bits {dict(sorted(hist.items()))}")
    for leaf in ("mlp.gate_proj", "mlp.down_proj", "linear_attn.out_proj", "self_attn.v_proj",
                 "linear_attn.in_proj_a"):
        chosen = sorted(b for k, b in bits.items() if k.endswith(leaf))
        if chosen:
            print(f"  {leaf:<26} {min(chosen)}..{max(chosen)} bits, median {chosen[len(chosen) // 2]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
