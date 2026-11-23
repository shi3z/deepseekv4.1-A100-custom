#!/usr/bin/env python3
"""Order a vocabulary by token frequency on a calibration corpus, for a banded head.

A NariQ banded output head stores its rows in frequency order and carries `output.vocab_gather` to put
them back (FORMAT.md).  The point is that the bands can then have different bitrates -- the published
3.0bpw file gives its first band 6 bits and most of the rest 2 -- so the tokens the model actually
emits are the ones it spends bits on.

This writes the permutation `order[p] = the token id at banded position p`, most frequent first, with
tokens the corpus never produces kept in id order at the end.

    python -m nariq.tools.vocab_order MODEL_DIR corpus.txt --out order.npy
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def counts(model: Path, corpus: Path, vocab: int, chunk: int = 1 << 20) -> np.ndarray:
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(model / "tokenizer.json"))
    out = np.zeros(vocab, dtype=np.int64)
    text = corpus.read_text(encoding="utf-8", errors="replace")
    for i in range(0, len(text), chunk):
        ids = np.asarray(tok.encode(text[i:i + chunk], add_special_tokens=False).ids, dtype=np.int64)
        if ids.size:
            out += np.bincount(ids, minlength=vocab)[:vocab]
    return out


def order_of(freq: np.ndarray) -> np.ndarray:
    """Most frequent first; ties and unseen tokens keep their id order (argsort is stable)."""
    return np.argsort(-freq, kind="stable").astype(np.int64)


def main(argv=None):
    import json

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=Path)
    ap.add_argument("corpus", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    config = json.loads((args.model / "config.json").read_text())
    vocab = int({**config, **config.get("text_config", {})}["vocab_size"])
    freq = counts(args.model, args.corpus, vocab)
    order = order_of(freq)
    np.save(args.out, order)
    seen = int((freq > 0).sum())
    top = freq[order[:1000]].sum() / max(freq.sum(), 1)
    print(f"{args.out}: {vocab} tokens, {seen} seen ({100 * seen / vocab:.1f}%), "
          f"the top 1000 cover {100 * top:.1f}% of the corpus")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
