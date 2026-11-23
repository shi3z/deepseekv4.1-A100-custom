"""Quantize one weight matrix into NariQ coded tensors.

A coded module is `(W, bits, row transform, column transform)` and nothing else: no model, no layer
names, no architecture.  `quantize_matrix` returns exactly the tensors a `native_trellis` export holds
(`trellis`, `block_scale`, `su`, `sv`, `row_scale`) plus the `quantization_config` record that
`conversion/trellis.py` reads, so the same function serves a 256x256 synthetic matrix and a 27B model.

The scale policy (the part the format leaves open) is:

  * `su`, `sv` are random signs from `seed`, which is what makes the block Hadamards a *randomised*
    Hadamard transform and the rotated matrix incoherent.
  * `row_scale` is 1 whenever the row side is rotated: a block Hadamard already equalises row norms, and a
    non-constant row scale would only reweight an error the Viterbi minimised uniformly (see FINDINGS.md,
    where the reference's `post` is also flat to within 2.5%).  With an identity row side there is no
    mixing, so rows are normalised individually.
  * `block_scale[b] = rms(rotated block b) / 36.9459 / fill`, i.e. the scale that puts each 16-column
    block's target at the grid's own standard deviation.  `fill` < 1 trades clipping for resolution.

Everything is computed against the *rounded* f16 block scale, so the encoder's target is the decoder's
grid exactly.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import format as F
from . import viterbi as V


@dataclass
class Coded:
    """One quantized module: the native export's tensors, its record, and what it cost."""
    bits: int
    k: int
    n: int
    trellis: np.ndarray                 # (K/16, N/16, 16*bits) int16
    block_scale: np.ndarray             # (K/16,) float16
    su: np.ndarray                      # (K,) float32   -> trellis_pre
    sv: np.ndarray                      # (N,) float32
    row_scale: np.ndarray               # (N,) float32   -> trellis_post = sv * row_scale
    record: dict = field(default_factory=dict)
    rel_error: float = float("nan")     # ||W_hat - W||_F / ||W||_F, measured on the decoded result

    @property
    def post(self) -> np.ndarray:
        return (self.sv * self.row_scale).astype(np.float32)

    def descriptor(self) -> list[int]:
        rows, cols = self.record["rows"], self.record["cols"]
        kind = {"none": 0}
        rk, rb = (0, 0) if rows == "none" else (1, int(rows[3:]))
        ck, cb = (0, 0) if cols == "none" else (1, int(cols[3:]))
        del kind
        return F.descriptor(self.n, self.k, rk, rb, ck, cb)

    def bytes_(self) -> np.ndarray:
        return F.codes_to_bytes(self.trellis, self.bits)

    def tensors(self) -> dict[str, np.ndarray]:
        """The native export's tensors for this module."""
        return {"trellis": self.trellis, "block_scale": self.block_scale, "su": self.su,
                "sv": self.sv, "row_scale": self.row_scale}


def side_name(kind: int, block: int) -> str:
    """The record's spelling of a side: `none` or `rht<block>`."""
    if kind == 0:
        return "none"
    if kind == 1:
        return f"rht{int(block)}"
    raise ValueError(f"only identity and block-Hadamard sides are supported here, got kind {kind}")


def default_block(n: int, cap: int = 2048) -> int:
    """The largest power of two that divides n, capped (and 0 for an identity side).

    This is the rule the published 3.0bpw file follows everywhere except the hidden dimension, which it
    rotates in blocks of 128 rather than 1024; pass `cols_block`/`rows_block` to reproduce that.
    """
    if n % 2:
        return 0
    block = 1
    while n % (2 * block) == 0 and 2 * block <= cap:
        block *= 2
    return block


def signs(n: int, rng: np.random.Generator) -> np.ndarray:
    return np.where(rng.integers(0, 2, size=n).astype(bool), 1.0, -1.0).astype(np.float32)


def rotate(w: np.ndarray, rows_block: int, cols_block: int) -> np.ndarray:
    """T_rows W T_cols for the symmetric block Hadamards (both sides optional)."""
    out = np.ascontiguousarray(w, dtype=np.float32)
    if rows_block:
        out = np.ascontiguousarray(F.rht(np.ascontiguousarray(out.T), rows_block).T)
    if cols_block:
        out = F.rht(out, cols_block)
    return out


def quantize_matrix(w: np.ndarray, bits: int, rows_block: int | None = None, cols_block: int | None = None,
                    seed: int = 0, fill: float = 1.0, device=None, dtype=None,
                    row_scale: np.ndarray | None = None, tile_batch: int | None = None,
                    kernel: bool = False) -> Coded:
    """Quantize an (N, K) weight matrix (row = output, column = input, as in a checkpoint).

    `rows_block` / `cols_block`: the Hadamard block of each side, 0 for identity, None for `default_block`.
    `kernel`: use the CUDA Viterbi (nariq.cuda) instead of the PyTorch reference.
    """

    w = np.ascontiguousarray(w, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"expected a matrix, got shape {w.shape}")
    n, k = w.shape
    F.tile_order(k, n)
    bits = F.check_bits(bits)
    rb = default_block(n) if rows_block is None else int(rows_block)
    cb = default_block(k) if cols_block is None else int(cols_block)
    rng = np.random.default_rng(seed)
    su, sv = signs(k, rng), signs(n, rng)

    if row_scale is None:
        if rb:
            row_scale = np.ones(n, dtype=np.float32)
        else:                                  # no row mixing: normalise each row, keep the mean at 1
            rms = np.sqrt((w ** 2).mean(axis=1))
            row_scale = (rms / max(rms.mean(), np.finfo(np.float32).tiny)).astype(np.float32)
            row_scale[row_scale == 0] = 1.0
    row_scale = np.ascontiguousarray(row_scale, dtype=np.float32)

    target = rotate(w / (sv * row_scale)[:, None] / su[None, :], rb, cb)
    block_rms = np.sqrt((target.reshape(n, k // F.TILE, F.TILE) ** 2).mean(axis=(0, 2)))
    scale = (block_rms / (F.GRID_STD * float(fill))).astype(np.float16)
    scale[scale == 0] = np.float16(np.finfo(np.float16).tiny)
    grid_target = target / np.repeat(scale.astype(np.float32), F.TILE)[None, :]

    tiles = V.tiles_of_matrix(grid_target)
    if kernel:
        from . import cuda as C
        windows, _ = C.quantize_tiles(tiles, bits, device=device or "cuda")
    else:
        batch = tile_batch or max(1, (1 << 27) // (F.RING * (65536 >> bits)))
        windows = np.empty((tiles.shape[0], F.RING), dtype=np.uint16)
        kwargs = {} if dtype is None else {"dtype": dtype}
        for i in range(0, tiles.shape[0], batch):
            windows[i:i + batch], _ = V.quantize_tiles(tiles[i:i + batch], bits, device=device, **kwargs)
    codes = V.windows_to_codes(windows, k, n, bits)

    coded = Coded(bits=bits, k=k, n=n, trellis=codes, block_scale=scale, su=su, sv=sv,
                  row_scale=row_scale,
                  record={"bits": bits, "rows": side_name(1 if rb else 0, rb),
                          "cols": side_name(1 if cb else 0, cb)})
    hat = reconstruct(coded)
    coded.rel_error = float(np.linalg.norm(hat - w) / max(np.linalg.norm(w), 1e-30))
    return coded


def reconstruct(coded: Coded) -> np.ndarray:
    """The (N, K) matrix a NariQ decoder will produce from this module."""
    return F.dequantize(coded.bytes_(), coded.k, coded.n, coded.bits, coded.block_scale,
                        coded.su, coded.post, coded.descriptor())
