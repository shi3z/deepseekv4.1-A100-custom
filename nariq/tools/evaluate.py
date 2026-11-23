#!/usr/bin/env python3
"""Take a native_trellis export to a measured NariQ GGUF: convert, check, perplexity, KL.

    python -m nariq.tools.evaluate EXPORT_DIR OUT.gguf --reference BF16.gguf

Steps, each skipped when its output already exists:

  1. `convert_hf_to_gguf.py` -> the NariQ GGUF
  2. `nariq/decode_reference.py` -> a dense BF16 decode of it, and `roundtrip_check` over a few of its
     coded tensors: this is what proves the file says what the encoder meant
  3. `llama-perplexity` on wikitext-2
  4. `test-trellis-model` + `compare_logits.py` against the BF16 model (quality) and against the file's
     own dense decode (a runtime check of the kernels, which is what the fork's release gate measures)

Everything is run through the fork's own binaries.  The report is written next to the GGUF.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from nariq.tools import measure  # noqa: E402

FORK = measure.FORK
CPU_BUILD = Path(os.environ.get("NARIQ_LLAMA_CPU_BUILD", str(FORK / "build-cpu")))


def convert(export: Path, gguf: Path) -> None:
    if gguf.exists():
        print(f"= {gguf} exists")
        return
    measure.run([sys.executable, FORK / "convert_hf_to_gguf.py", export, "--outfile", gguf,
                 "--outtype", "bf16", "--no-mtp"], log=gguf.with_suffix(".convert.log"))


def dense(gguf: Path, out: Path) -> None:
    if out.exists():
        print(f"= {out} exists")
        return
    measure.run([sys.executable, FORK / "nariq" / "decode_reference.py", gguf, out,
                 "--library", CPU_BUILD / "bin" / "libggml-base.so", "--outtype", "bf16",
                 "--threads", 8], log=out.with_suffix(".decode.log"))


def parameters(gguf: Path) -> int:
    """The model's weight count, from the GGUF's own tensor shapes (a coded tensor is [K, N])."""
    import os
    import sys as _sys
    gguf_py = Path(os.environ.get("NARIQ_GGUF_PY", "/mnt/ssd/git/nari-llama.cpp/gguf-py"))
    if gguf_py.exists() and str(gguf_py) not in _sys.path:
        _sys.path.insert(0, str(gguf_py))
    import gguf as G
    total = 0
    for t in G.GGUFReader(gguf).tensors:
        n = 1
        for d in t.shape:
            n *= int(d)
        total += n
    return total


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("export", type=Path)
    ap.add_argument("gguf", type=Path)
    ap.add_argument("--reference", type=Path, default=None, help="BF16 GGUF for the quality KL")
    ap.add_argument("--modules", type=int, default=6, help="coded tensors to round-trip check")
    ap.add_argument("--ngl", type=int, default=99)
    ap.add_argument("--chunks", type=int, default=32)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--skip-dense", action="store_true")
    ap.add_argument("--ngl-ref", type=int, default=0,
                    help="--gpu-layers for the BF16 reference capture (it does not fit one GPU)")
    args = ap.parse_args(argv)

    report: dict = {"export": str(args.export), "gguf": str(args.gguf)}
    convert(args.export, args.gguf)
    report["bytes"] = args.gguf.stat().st_size
    report["parameters"] = parameters(args.gguf)
    report["bits_per_weight"] = 8.0 * report["bytes"] / max(report["parameters"], 1)

    if not args.skip_dense:
        densefile = args.gguf.with_name(args.gguf.stem + "-dense.gguf")
        dense(args.gguf, densefile)
        out = measure.run([sys.executable, "-m", "nariq.tools.roundtrip_check", args.export,
                           args.gguf, densefile, "--modules", args.modules])
        report["roundtrip"] = out.strip().splitlines()[-1]
        report["runtime_kl"] = measure.kl(densefile, args.gguf,
                                          args.gguf.with_name(args.gguf.stem + "-klrt"), measure.PROMPT,
                                          args.ngl, 32, 32, min(args.threads, 12), 1e-3, 0.98)

    report["ppl"] = measure.perplexity(args.gguf, measure.WIKITEXT, args.ngl, 2048, args.chunks,
                                       args.threads, args.gguf.with_suffix(".ppl.json"))
    if args.reference:
        report["quality_kl"] = measure.kl(args.reference, args.gguf,
                                          args.gguf.with_name(args.gguf.stem + "-klq"), measure.PROMPT,
                                          args.ngl, 32, 32, min(args.threads, 12), 1.0, 0.0,
                                          ngl_ref=args.ngl_ref)
    path = args.gguf.with_suffix(".report.json")
    path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
