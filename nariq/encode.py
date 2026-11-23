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
grid exactly.  `device="cuda"` runs the rotation, scaling, tiling, packing and reconstruction on the GPU
(`nariq.fast`) and the Viterbi in the CUDA kernel (`nariq.cuda`); the default CPU path is the readable
NumPy/PyTorch reference and is some 40x slower.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import format as F
from . import viterbi as V

# The Hadamard block each dimension gets in the published 3.0bpw release.  Everything except the hidden
# size follows `default_block` (the largest power of two dividing it, capped at 4096, identity below
# 128); 5120 is rotated in blocks of 128 there rather than 1024, for a reason the file does not record.
RELEASE_BLOCKS = {5120: 128}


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
    rel_error: float = float("nan")     # ||W_hat - W||_F / ||W||_F of the decoded result
    clipped: float = float("nan")       # fraction of targets outside the grid's range

    @property
    def post(self) -> np.ndarray:
        return (self.sv * self.row_scale).astype(np.float32)

    @property
    def rows_block(self) -> int:
        return 0 if self.record["rows"] == "none" else int(self.record["rows"][3:])

    @property
    def cols_block(self) -> int:
        return 0 if self.record["cols"] == "none" else int(self.record["cols"][3:])

    def descriptor(self) -> list[int]:
        rb, cb = self.rows_block, self.cols_block
        return F.descriptor(self.n, self.k, 1 if rb else 0, rb, 1 if cb else 0, cb)

    def bytes_(self) -> np.ndarray:
        return F.codes_to_bytes(self.trellis, self.bits)

    def nbytes(self) -> int:
        return self.k * self.n * self.bits // 8 + 2 * (self.k // F.TILE) + 4 * (self.k + self.n)

    def tensors(self) -> dict[str, np.ndarray]:
        """The native export's tensors for this module."""
        return {"trellis": self.trellis, "block_scale": self.block_scale, "su": self.su,
                "sv": self.sv, "row_scale": self.row_scale}


def side_name(block: int) -> str:
    """The record's spelling of a side: `none` or `rht<block>`."""
    return "none" if not block else f"rht{int(block)}"


def default_block(n: int, cap: int = 4096, floor: int = 128) -> int:
    """The largest power of two dividing n, capped at `cap`; 0 (identity) below `floor`.

    Reproduces the published file's choice for every dimension except the hidden size, which it rotates
    in blocks of 128 (see RELEASE_BLOCKS): 10240 -> 2048, 17408 -> 1024, 12288 -> 4096, 1024 -> 1024,
    15488 -> 128, 15616 -> 256, 48 -> identity.
    """
    block = 1
    while n % (2 * block) == 0 and 2 * block <= cap:
        block *= 2
    return block if block >= floor else 0


def release_block(n: int) -> int:
    """`default_block` with the published file's exceptions applied."""
    return RELEASE_BLOCKS.get(int(n), default_block(int(n)))


def signs(n: int, rng: np.random.Generator) -> np.ndarray:
    return np.where(rng.integers(0, 2, size=n).astype(bool), 1.0, -1.0).astype(np.float32)


def rotate(w: np.ndarray, rows_block: int, cols_block: int) -> np.ndarray:
    """T_rows W T_cols for the symmetric block Hadamards (NumPy; `nariq.fast.rotate` is the GPU twin)."""
    out = np.ascontiguousarray(w, dtype=np.float32)
    if rows_block:
        out = np.ascontiguousarray(F.rht(np.ascontiguousarray(out.T), rows_block).T)
    if cols_block:
        out = F.rht(out, cols_block)
    return out


def _row_scale(w, rb: int, xp, n: int):
    """1 when the row side is rotated, otherwise each row's rms normalised to mean 1."""
    if rb:
        return xp.ones(n, dtype=xp.float32 if xp is np else None)
    rms = (w ** 2).mean(axis=1) ** 0.5
    mean = rms.mean()
    out = rms / (mean if float(mean) > 0 else 1.0)
    out = xp.where(out == 0, 1.0, out) if xp is np else out.masked_fill(out == 0, 1.0)
    return out


def quantize_matrix(w: np.ndarray, bits: int, rows_block: int | None = None, cols_block: int | None = None,
                    seed: int = 0, fill: float = 1.0, device=None, dtype=None,
                    row_scale: np.ndarray | None = None, tile_batch: int | None = None,
                    kernel: bool | None = None, verify: str = "sample") -> Coded:
    """Quantize an (N, K) weight matrix (row = output, column = input, as in a checkpoint).

    `rows_block` / `cols_block`: the Hadamard block of each side, 0 for identity, None for
    `release_block`.  `verify`: "none", "sample" (decode a slice of the packed bytes and compare with the
    Viterbi's own grid) or "full" (decode everything).
    """
    import torch

    w = np.ascontiguousarray(w, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"expected a matrix, got shape {w.shape}")
    n, k = w.shape
    F.tile_order(k, n)
    bits = F.check_bits(bits)
    rb = release_block(n) if rows_block is None else int(rows_block)
    cb = release_block(k) if cols_block is None else int(cols_block)
    rng = np.random.default_rng(seed)
    su, sv = signs(k, rng), signs(n, rng)
    cuda = device is not None and str(device) != "cpu"
    if kernel is None:
        kernel = cuda

    if cuda:
        from . import fast as FA
        from . import cuda as C
        dev = torch.device(device)
        wt = torch.from_numpy(w).to(dev)
        sut, svt = torch.from_numpy(su).to(dev), torch.from_numpy(sv).to(dev)
        rs = (torch.from_numpy(np.ascontiguousarray(row_scale, dtype=np.float32)).to(dev)
              if row_scale is not None else _row_scale(wt, rb, torch, n).to(dev))
        target = FA.rotate(wt / (svt * rs)[:, None] / sut[None, :], rb, cb)
        block_rms = (target.reshape(n, k // F.TILE, F.TILE) ** 2).mean(dim=(0, 2)).sqrt()
        scale = block_rms.to(torch.float16).clamp(min=float(np.finfo(np.float16).tiny))
        scale = (block_rms / (F.GRID_STD * float(fill))).to(torch.float16)
        scale = torch.where(scale == 0, torch.full_like(scale, float(np.finfo(np.float16).tiny)), scale)
        grid_target = target / scale.to(torch.float32).repeat_interleave(F.TILE)[None, :]
        clipped = float((grid_target.abs() > 126).to(torch.float32).mean())
        tiles = FA.tiles_of_matrix(grid_target).cpu().numpy()
        del target, grid_target
        windows, values = (C.quantize_tiles(tiles, bits, device=device) if kernel else
                           V.quantize_tiles(tiles, bits, device=device, **({} if dtype is None else {"dtype": dtype})))
        words = FA.pack_windows(windows, bits, device=dev)
        grid = FA.matrix_of_tiles(torch.from_numpy(values.astype(np.float32)).to(dev), k, n)
        post = (svt * rs)
        hat = FA.dequantize(grid, scale, sut, post, rb, cb)
        rel = float((hat - wt).norm() / max(float(wt.norm()), 1e-30))
        scale, su_out, rs_out = scale.cpu().numpy(), su, rs.cpu().numpy().astype(np.float32)
        del wt, hat, grid
        torch.cuda.empty_cache()
    else:
        rs = (np.ascontiguousarray(row_scale, dtype=np.float32) if row_scale is not None
              else _row_scale(w, rb, np, n).astype(np.float32))
        target = rotate(w / (sv * rs)[:, None] / su[None, :], rb, cb)
        block_rms = np.sqrt((target.reshape(n, k // F.TILE, F.TILE) ** 2).mean(axis=(0, 2)))
        scale = (block_rms / (F.GRID_STD * float(fill))).astype(np.float16)
        scale[scale == 0] = np.float16(np.finfo(np.float16).tiny)
        grid_target = target / np.repeat(scale.astype(np.float32), F.TILE)[None, :]
        clipped = float((np.abs(grid_target) > 126).mean())
        tiles = V.tiles_of_matrix(grid_target)
        batch = tile_batch or max(1, (1 << 27) // (F.RING * (65536 >> bits)))
        windows = np.empty((tiles.shape[0], F.RING), dtype=np.uint16)
        values = np.empty((tiles.shape[0], F.RING), dtype=np.int16)
        kwargs = {} if dtype is None else {"dtype": dtype}
        for i in range(0, tiles.shape[0], batch):
            windows[i:i + batch], values[i:i + batch] = V.quantize_tiles(tiles[i:i + batch], bits,
                                                                         device=device, **kwargs)
        words = F.pack(windows, bits)
        su_out, rs_out = su, rs
        rel = float("nan")

    kt, nt = F.tile_order(k, n)
    u16 = words.reshape(nt, kt, -1).view(np.uint16).reshape(nt, kt, 16 * bits)
    codes = np.ascontiguousarray(u16.transpose(1, 0, 2)).view(np.int16)
    coded = Coded(bits=bits, k=k, n=n, trellis=codes, block_scale=scale, su=su_out, sv=sv,
                  row_scale=rs_out, clipped=clipped,
                  record={"bits": bits, "rows": side_name(rb), "cols": side_name(cb)})

    if verify != "none":
        grid_want = V.matrix_of_tiles(values, k, n)
        rows = n if verify == "full" else min(n, 16 * max(1, nt // 64))
        got = F.decode_grid(coded.bytes_()[:rows], k, rows, bits)
        if not np.array_equal(got, grid_want[:rows]):
            raise AssertionError("the packed bytes do not decode to the grid the Viterbi chose")
    if not np.isfinite(rel):
        rel = float(np.linalg.norm(reconstruct(coded) - w) / max(np.linalg.norm(w), 1e-30))
    coded.rel_error = rel
    return coded


def reconstruct(coded: Coded) -> np.ndarray:
    """The (N, K) matrix a NariQ decoder will produce from this module (NumPy, the fork's own order)."""
    return F.dequantize(coded.bytes_(), coded.k, coded.n, coded.bits, coded.block_scale,
                        coded.su, coded.post, coded.descriptor())
