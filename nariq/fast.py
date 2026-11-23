"""GPU paths for the parts of the encoder that are not the Viterbi.

`nariq.format` is the readable NumPy definition and the thing the tests check against the fork; this
module is the same arithmetic in torch, for whole-model runs.  On a 5120x17408 matrix the NumPy
rotation costs about as much as the Viterbi kernel itself, so the rotation, the block scale, the tiling
and the reconstruction all move to the GPU here.
"""

from __future__ import annotations

import numpy as np
import torch

from . import format as F


def fwht(v: torch.Tensor, block: int) -> torch.Tensor:
    """Normalised Sylvester butterflies on the last axis in blocks of `block`, then one multiply.

    Same order as `ggml_trellis_rht` / `nariq.format.rht`, so the result matches to the last bit in
    float32 (each butterfly is one add and one subtract).
    """
    n = v.shape[-1]
    if block < 2 or block & (block - 1) or n % block:
        raise ValueError(f"fwht needs a power-of-two block >= 2 dividing {n}, got {block}")
    lead = v.shape[:-1]
    x = v.reshape(-1, n // block, block)
    h = 1
    while h < block:
        x = x.reshape(x.shape[0], x.shape[1], -1, 2, h)
        a, b = x[:, :, :, 0, :], x[:, :, :, 1, :]
        x = torch.cat([a + b, a - b], dim=-1).reshape(x.shape[0], x.shape[1], block)
        h *= 2
    return (x * float(np.float32(block ** -0.5))).reshape(*lead, n)


def rotate(w: torch.Tensor, rows_block: int, cols_block: int) -> torch.Tensor:
    """T_rows W T_cols for the symmetric block Hadamards (either side may be 0 = identity)."""
    out = w
    if rows_block:
        out = fwht(out.transpose(0, 1).contiguous(), rows_block).transpose(0, 1).contiguous()
    if cols_block:
        out = fwht(out, cols_block)
    return out


def tiles_of_matrix(grid_target: torch.Tensor) -> torch.Tensor:
    """(N, K) -> (N/16 * K/16, 256) ring-order tiles, output-tile-major."""
    n, k = grid_target.shape
    kt, nt = F.tile_order(k, n)
    flat = grid_target.reshape(nt, F.TILE, kt, F.TILE).permute(0, 2, 1, 3).reshape(nt * kt, F.RING)
    perm = torch.as_tensor(F.tile_perm(), device=grid_target.device)
    return flat[:, perm].contiguous()


def matrix_of_tiles(tiles: torch.Tensor, k: int, n: int) -> torch.Tensor:
    kt, nt = F.tile_order(k, n)
    perm = torch.as_tensor(F.tile_perm(), device=tiles.device)
    flat = torch.empty_like(tiles)
    flat[:, perm] = tiles
    return flat.reshape(nt, kt, F.TILE, F.TILE).permute(0, 2, 1, 3).reshape(n, k)


def dequantize(grid: torch.Tensor, block_scale: torch.Tensor, su: torch.Tensor, post: torch.Tensor,
               rows_block: int, cols_block: int) -> torch.Tensor:
    """W = diag(post) T_rows^T (grid * s16) T_cols diag(su), the decoder's own order, in float32.

    The transforms are symmetric, so T^T = T; `grid` is the integer grid as the decoder reads it.
    """
    n, k = grid.shape
    w = grid.to(torch.float32) * block_scale.to(torch.float32).repeat_interleave(F.TILE)[None, :]
    if cols_block:
        w = fwht(w, cols_block)
    w = w * su[None, :]
    if rows_block:
        w = fwht(w.transpose(0, 1).contiguous(), rows_block).transpose(0, 1).contiguous()
    return w * post[:, None]


def pack_windows(windows: np.ndarray, bits: int, device=None, chunk: int = 1 << 17) -> np.ndarray:
    """(T, 256) uint16 ring windows -> (T, 8*bits) uint32 tile words, on the GPU.

    Position p's own bits are the low `bits` of its window and land at stream positions
    [p*bits, (p+1)*bits); stream bit q is bit 31 - q % 32 of word q / 32.  Chunked, because the bit
    stream of a whole embedding matrix (5 million tiles) would be 20 GiB of int64.
    """
    bits = F.check_bits(bits)
    total = F.RING * bits
    out = np.empty((windows.shape[0], total // 32), dtype=np.uint32)
    shift = torch.arange(bits - 1, -1, -1, device=device, dtype=torch.int32)
    word = (torch.arange(total, device=device) // 32)
    bit = 31 - (torch.arange(total, device=device) % 32)
    for start in range(0, windows.shape[0], chunk):
        w = torch.as_tensor(windows[start:start + chunk].astype(np.int32), device=device)
        t = w.shape[0]
        stream = ((w[:, :, None] >> shift[None, None, :]) & 1).reshape(t, total)   # MSB first
        acc = torch.zeros((t, total // 32), dtype=torch.int64, device=w.device)
        acc.scatter_add_(1, word[None, :].expand(t, -1), stream.to(torch.int64) << bit[None, :])
        out[start:start + chunk] = acc.cpu().numpy().astype(np.uint32)
    return out
