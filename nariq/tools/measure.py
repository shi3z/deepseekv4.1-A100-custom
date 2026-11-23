#!/usr/bin/env python3
"""Measure a NariQ GGUF: perplexity, and FP32-logit KL against another GGUF.

Both measurements run the fork's own binaries, so they are the same numbers its release gating uses:

  ppl   llama-perplexity over a raw text file (wikitext-2 test by default)
  kl    test-trellis-model captures complete FP32 vocabulary logits from two models and
        nariq/compare_logits.py reports mean/max KL, top-1 agreement and greedy-token equality

What each one means matters.  KL against a *dense decode of the same file* is a runtime check: it says
the kernels read the codes correctly and nothing about quantization quality.  KL against the original
BF16 model is the quality measurement, and perplexity is the end-to-end one.

    python -m nariq.tools.measure ppl model.gguf --ngl 99 --chunks 32
    python -m nariq.tools.measure kl bf16.gguf nariq.gguf --predict 32
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

BUILD = Path(os.environ.get("NARIQ_LLAMA_BUILD", "/mnt/ssd/git/nari-llama.cpp/build-cuda"))
FORK = Path(os.environ.get("NARIQ_LLAMA_SRC", "/mnt/ssd/git/nari-llama.cpp"))
WIKITEXT = Path("/mnt/ssdraid/git/deepseekv4.1/data/wikitext-2-raw/wiki.test.raw")
PROMPT = ("Trellis-coded quantization replaces a scalar codebook with a path through a tail-biting "
          "trellis, so the codes of neighbouring weights are not independent. ")


def run(cmd: list[str], log: Path | None = None, env: dict | None = None,
        allow_fail: bool = False) -> str:
    print("+ " + " ".join(str(c) for c in cmd), flush=True)
    proc = subprocess.run([str(c) for c in cmd], capture_output=True, text=True,
                          env={**os.environ, **(env or {})})
    out = proc.stdout + proc.stderr
    if log:
        log.write_text(out)
    if proc.returncode and not allow_fail:
        print(out[-4000:])
        raise SystemExit(f"{cmd[0]} failed with {proc.returncode}")
    return out


def perplexity(model: Path, text: Path, ngl: int, ctx: int, chunks: int, threads: int,
               out: Path | None) -> dict:
    cmd = [BUILD / "bin" / "llama-perplexity", "-m", model, "-f", text, "-c", ctx,
           "-ngl", ngl, "-t", threads, "--chunks", chunks]
    log = run(cmd, log=out.with_suffix(".log") if out else None)
    final = re.findall(r"Final estimate: PPL = ([\d.]+) \+/- ([\d.]+)", log)
    report = {"model": str(model), "text": str(text), "ctx": ctx, "chunks": chunks,
              "ppl": float(final[-1][0]) if final else None,
              "ppl_stderr": float(final[-1][1]) if final else None}
    if report["ppl"] is None:
        tail = re.findall(r"\[\d+\]([\d.]+),?", log)
        report["ppl_running"] = float(tail[-1]) if tail else None
    if out:
        out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return report


def capture(model: Path, prefix: Path, prompt: str, ngl: int, ubatch: int, predict: int,
            threads: int, force: Path | None = None) -> Path:
    """Capture complete FP32 logits.  `force` teacher-forces the reference's own generated tokens,
    which two different models need: compare_logits requires the same token sequence, and a quantized
    model left to sample greedily will diverge from the BF16 one within a few tokens."""
    binary = BUILD / "bin" / "test-trellis-model"
    if not binary.exists():
        raise SystemExit(f"{binary} is missing: build the target test-trellis-model")
    cmd = [binary, "--model", model, "--output", prefix, "--prompt", prompt, "--gpu-layers", ngl,
           "--ubatch", ubatch, "--predict", predict, "--threads", threads]
    if force is not None:
        cmd += ["--force", str(force) + ".json"]
    run(cmd, log=Path(str(prefix) + ".capture.log"))
    return prefix


def kl(reference: Path, candidate: Path, work: Path, prompt: str, ngl: int, ubatch: int, predict: int,
       threads: int, max_kl: float, min_top1: float, ngl_ref: int | None = None) -> dict:
    """`ngl_ref` offloads the reference differently -- a 51 GiB BF16 model does not fit one A100, and
    the capture is only a few dozen forward passes, so 0 (all CPU) is fine for it."""
    work.mkdir(parents=True, exist_ok=True)
    a = capture(reference, work / "reference", prompt, ngl if ngl_ref is None else ngl_ref,
                ubatch, predict, threads)
    b = capture(candidate, work / "candidate", prompt, ngl, ubatch, predict, threads, force=a)
    out = work / "compare.json"
    # compare_logits exits nonzero when its own gate fails, and for a cross-model comparison that
    # gate is meaningless: greedy_ids_equal is false by construction once the models differ.
    run([sys.executable, FORK / "nariq" / "compare_logits.py", a, b, "--max-kl", max_kl,
         "--min-top1", min_top1, "--output", out], allow_fail=True)
    if not out.exists():
        raise SystemExit("compare_logits wrote no report")
    report = json.loads(out.read_text())
    report.pop("per_row_kl", None)
    print(json.dumps(report, indent=2))
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("ppl", help="perplexity over a raw text file")
    p.add_argument("model", type=Path)
    p.add_argument("--text", type=Path, default=WIKITEXT)
    p.add_argument("--ngl", type=int, default=99)
    p.add_argument("--ctx", type=int, default=2048)
    p.add_argument("--chunks", type=int, default=32)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--out", type=Path, default=None)

    q = sub.add_parser("kl", help="FP32-logit KL between two models")
    q.add_argument("reference", type=Path)
    q.add_argument("candidate", type=Path)
    q.add_argument("--work", type=Path, default=Path("/mnt/ssd/nariq-work/kl"))
    q.add_argument("--prompt", default=PROMPT)
    q.add_argument("--ngl", type=int, default=99)
    q.add_argument("--ubatch", type=int, default=32)      # test-trellis-model bounds: 1..32
    q.add_argument("--predict", type=int, default=32)
    q.add_argument("--threads", type=int, default=8)       # ... and 1..12 threads
    q.add_argument("--max-kl", type=float, default=1e-3)
    q.add_argument("--min-top1", type=float, default=0.98)
    q.add_argument("--ngl-ref", type=int, default=None, help="--gpu-layers for the reference capture")

    args = ap.parse_args(argv)
    if args.cmd == "ppl":
        perplexity(args.model, args.text, args.ngl, args.ctx, args.chunks, args.threads, args.out)
    else:
        kl(args.reference, args.candidate, args.work, args.prompt, args.ngl, args.ubatch,
           args.predict, args.threads, args.max_kl, args.min_top1, args.ngl_ref)


if __name__ == "__main__":
    main()
