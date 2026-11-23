"""Read a llama.cpp importance matrix and turn it into per-input-channel weights for the encoder.

`llama-imatrix` records, for every matrix it sees, the sum of squares of each *input* channel over the
calibration run (`<tensor>.in_sum2`) and the number of tokens (`<tensor>.counts`).  Their ratio is the
mean activation power h_j of input channel j, which is the diagonal of that module's Hessian: the loss
a weight error causes is `tr(dW H dW^T)`, and for a diagonal H that is `sum_j h_j ||dW[:, j]||^2`.

The NariQ format has a slot for exactly this.  A coded linear computes
`W = diag(post) T_rows^T W_hat T_cols diag(pre)`, so column j of W is `pre[j]` times a column of the
rest, and the weighted error becomes `sum_j h_j pre[j]^2 ||dM[:, j]||^2`.  The Viterbi makes `||dM||`
uniform (the transforms are orthogonal and mix columns only inside a rotation block), so setting
`pre[j] ∝ 1 / sqrt(h_j)` makes `h_j pre[j]^2` constant: the quantizer then spends its bits where the
activations actually are.  That is what `importance_scale` returns.

The published 3.0bpw file does *not* do this -- its `|pre|` is a +-2.5% modulation uncorrelated between
modules that share an input (FINDINGS.md section 6) -- so this is our own choice, to be judged by
perplexity and KL, not by its resemblance to the reference.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

GGUF_PY = Path(os.environ.get("NARIQ_GGUF_PY", "/mnt/ssd/git/nari-llama.cpp/gguf-py"))

# HF leaf -> the GGUF tensors whose input is the same activation, best first.  The Qwen3.5 conversion
# merges some linears (attn_qkv_gate, ssm_beta_alpha_cat), and a merged tensor's input is shared by
# every part of it, so its imatrix row is the right one for each part.
LEAF_SOURCES = {
    "mlp.gate_proj": ("ffn_gate", "ffn_up"),
    "mlp.up_proj": ("ffn_up", "ffn_gate"),
    "mlp.down_proj": ("ffn_down",),
    "self_attn.q_proj": ("attn_q", "attn_k", "attn_v"),
    "self_attn.k_proj": ("attn_k", "attn_q", "attn_v"),
    "self_attn.v_proj": ("attn_v", "attn_k", "attn_q"),
    "self_attn.o_proj": ("attn_output",),
    "linear_attn.in_proj_qkv": ("attn_qkv_gate", "attn_qkv", "attn_gate"),
    "linear_attn.in_proj_z": ("attn_qkv_gate", "attn_gate", "attn_qkv"),
    "linear_attn.in_proj_a": ("ssm_beta_alpha", "ssm_beta_alpha_cat", "ssm_alpha", "ssm_beta", "attn_qkv_gate"),
    "linear_attn.in_proj_b": ("ssm_beta_alpha", "ssm_beta_alpha_cat", "ssm_beta", "ssm_alpha", "attn_qkv_gate"),
    "linear_attn.out_proj": ("ssm_out",),
    "embed_tokens": (),      # a row lookup, not a matmul: no activation statistics
}


def read(path: str | Path) -> dict[str, np.ndarray]:
    """{tensor name: mean square activation per input channel} from an imatrix GGUF."""
    if str(GGUF_PY) not in sys.path and GGUF_PY.exists():
        sys.path.insert(0, str(GGUF_PY))
    import gguf

    tensors = {t.name: t for t in gguf.GGUFReader(path).tensors}
    out = {}
    for name, t in tensors.items():
        if not name.endswith(".in_sum2"):
            continue
        base = name[: -len(".in_sum2")]
        counts = tensors.get(base + ".counts")
        total = float(np.asarray(counts.data, dtype=np.float64).sum()) if counts is not None else 1.0
        sums = np.asarray(t.data, dtype=np.float64).reshape(-1, int(t.shape[0])).sum(axis=0)
        out[base] = (sums / max(total, 1.0)).astype(np.float32)
    return out


def for_module(stats: dict[str, np.ndarray], key: str, k: int) -> np.ndarray | None:
    """The input-channel power of an export module key like `layers.3.mlp.gate_proj`, or None."""
    if key == "lm_head":
        value = stats.get("output.weight")
        return value if value is not None and value.size == k else None
    if not key.startswith("layers."):
        return None
    parts = key.split(".", 2)
    layer, leaf = parts[1], parts[2]
    for source in LEAF_SOURCES.get(leaf, ()):
        value = stats.get(f"blk.{layer}.{source}.weight")
        if value is not None and value.size == k:
            return value
    return None


def importance_scale(h: np.ndarray, alpha: float = 0.5, clamp: float = 16.0,
                     floor: float = 1e-8) -> np.ndarray:
    """The `pre` magnitude of a diagonal-Hessian weighting: h^(-alpha/2), normalised and clamped.

    alpha = 1 is the exact diagonal-Hessian weighting; smaller values temper it, as AWQ-style methods
    do, because h is estimated from a short calibration run and the diagonal is only part of the
    Hessian.  Swept on real 3-bit modules against the activation-weighted error: 0.5 wins
    (blk.0.mlp.down_proj 0.1304 -> 0.1049, blk.0.linear_attn.out_proj 0.1308 -> 0.0392), with 0.25
    close behind and 1.0 clearly worse.  A clamp of 16 is where the sweep flattens.  Normalised to geometric mean 1 so the block scales stay where they were, and clamped to
    [1/clamp, clamp]: activation power spans seven orders of magnitude here, and an unbounded
    per-column scale would hand the whole block scale to one column.
    """
    h = np.asarray(h, dtype=np.float64)
    h = np.maximum(h, max(float(h.max()) * floor, np.finfo(np.float64).tiny))
    scale = h ** (-0.5 * float(alpha))
    scale /= np.exp(np.log(scale).mean())
    return np.clip(scale, 1.0 / clamp, clamp).astype(np.float32)
