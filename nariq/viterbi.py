"""The tail-biting Viterbi quantizer for NariQ tiles, in PyTorch.

Structure and state convention are exllamav3's `quantize_tiles_kernel` (exllamav3_ext/quant), with the
codebook replaced by NariQ's integer grid:

  * A tile is a ring of 256 positions.  Position p's 16-bit window is `(window[p-1] << k | new_bits[p])`
    mod 2^16, so its low k bits are new and the rest are inherited (tail-biting).
  * The trellis node after position p is `e = window[p] & (2^(16-k) - 1)`, so there are `2^(16-k)` nodes
    and `2^k` edges out of each.  A candidate window at position p is `(c << (16-k)) | e` for c in
    [0, 2^k), and its predecessor node is that window `>> k`.
  * The ring is closed in two passes, as the kernel does: one unconstrained pass started half a ring
    away (roll = 128) whose traceback only reveals the node entering position 0, then one pass that
    forces that node at both ends.

Costs are squared errors against the target, in the grid's own units divided by 128.  The division is
exact in fp16 (every grid value `v / 128` with |v| <= 126 is representable), which is what makes a
half-precision cost array safe here: NariQ's grid is 37x wider than EXL3's unit-variance codebook, and
summing 256 unscaled squared errors would overflow fp16.
"""

from __future__ import annotations

import numpy as np
import torch

from . import format as F

COST_SCALE = 128.0          # grid units per cost unit; a power of two, so exact in fp16


def trellis_tables(bits: int, device=None, dtype=torch.float32):
    """(values, pred) of shape (2^bits, 2^(16-bits)): the candidate windows' grid values and predecessors.

    values[c, e] is the grid value of window `(c << (16 - bits)) | e` divided by COST_SCALE; pred[c, e] is
    that window's predecessor node.
    """
    bits = F.check_bits(bits)
    n_edge = 65536 >> bits
    e = np.arange(n_edge, dtype=np.int64)
    c = np.arange(1 << bits, dtype=np.int64)
    window = (c[:, None] << (16 - bits)) | e[None, :]
    values = F.codebook()[window].astype(np.float32) / COST_SCALE
    pred = (window >> bits).astype(np.int64)
    return (torch.as_tensor(values, device=device).to(dtype),
            torch.as_tensor(pred, device=device))


def _forward(target: torch.Tensor, values: torch.Tensor, pred: torch.Tensor, bits: int,
             roll: int, pre_node: torch.Tensor | None):
    """One Viterbi sweep over the ring.  Returns (final costs, history) with history[i] the chosen
    predecessor node of step i (ring position (i + roll) mod 256)."""
    t, ring = target.shape
    n_edge = values.shape[1]
    cost = None
    history = torch.empty((ring, t, n_edge), dtype=torch.int16 if n_edge > 256 else torch.uint8,
                          device=target.device)
    for i in range(ring):
        w = target[:, (i + roll) % ring].view(t, 1, 1)
        err = (values.unsqueeze(0) - w) ** 2                       # (T, C, E)
        if cost is None:
            if pre_node is not None:                               # position 0 of the closing pass
                err = err + torch.where(pred.unsqueeze(0) == pre_node.view(t, 1, 1),
                                        torch.zeros((), dtype=err.dtype, device=err.device),
                                        torch.full((), float("inf"), dtype=err.dtype, device=err.device))
            cand = err
        else:
            cand = cost[:, pred.reshape(-1)].view(t, *pred.shape) + err
        cost, arg = cand.min(dim=1)
        history[i] = pred.reshape(-1)[(arg * n_edge + torch.arange(n_edge, device=target.device)).reshape(-1)] \
            .view(t, n_edge).to(history.dtype)
    return cost, history


def _traceback(history: torch.Tensor, node: torch.Tensor, roll: int, stop: int | None):
    """Walk `history` backwards from `node`.  With stop=None returns every visited node per ring position;
    otherwise returns only the node reached at ring position `stop`."""
    ring, t, _ = history.shape
    rows = torch.arange(t, device=history.device)
    nodes = torch.empty((ring, t), dtype=torch.int64, device=history.device)
    reached = node
    for i in range(ring - 1, -1, -1):
        ri = (i + roll) % ring
        nodes[ri] = node
        prev = history[i][rows, node].to(torch.int64)
        node = prev
        if stop is not None and ri == stop:
            return prev
    return nodes


def quantize_tiles(target: np.ndarray | torch.Tensor, bits: int, device=None,
                   dtype=torch.float32) -> tuple[np.ndarray, np.ndarray]:
    """Quantize (T, 256) ring-order targets (in grid units) to the trellis.

    Returns (windows, values): (T, 256) uint16 tail-biting windows and the (T, 256) int16 grid values they
    decode to, both in ring order.
    """
    bits = F.check_bits(bits)
    tgt = torch.as_tensor(np.asarray(target), dtype=torch.float32, device=device) / COST_SCALE
    if tgt.ndim != 2 or tgt.shape[1] != F.RING:
        raise ValueError(f"targets must be (T, {F.RING}), got {tuple(tgt.shape)}")
    tgt = tgt.to(dtype)
    values, pred = trellis_tables(bits, tgt.device, dtype)
    ring, n_edge = F.RING, values.shape[1]

    cost, history = _forward(tgt, values, pred, bits, ring // 2, None)
    best = cost.argmin(dim=1)
    end_node = _traceback(history, best, ring // 2, stop=0)
    _, history = _forward(tgt, values, pred, bits, 0, end_node)
    nodes = _traceback(history, end_node, 0, stop=None)             # (256, T) node *entering* each position

    # `nodes[p]` is the node *leaving* position p, so window[p] = (nodes[p - 1] << bits) | nodes[p]: the
    # two operands' overlapping bits agree, so the OR reconstructs the 16-bit window exactly (docstring).
    entering = torch.roll(nodes, 1, dims=0)
    windows = ((entering << bits) | nodes) & 0xFFFF
    w = windows.T.contiguous().cpu().numpy().astype(np.uint16)
    return w, F.codebook()[w.astype(np.int64)]


def tiles_of_matrix(grid_target: np.ndarray) -> np.ndarray:
    """(N, K) targets -> (N/16 * K/16, 256) ring-order tiles, output-tile-major (tile (J, i) at J*kt + i)."""
    n, k = grid_target.shape
    kt, nt = F.tile_order(k, n)
    tiles = grid_target.reshape(nt, F.TILE, kt, F.TILE).transpose(0, 2, 1, 3).reshape(nt * kt, F.RING)
    return np.ascontiguousarray(tiles[:, F.tile_perm()])


def matrix_of_tiles(tiles: np.ndarray, k: int, n: int) -> np.ndarray:
    """The inverse of `tiles_of_matrix` on ring-order tile values."""
    kt, nt = F.tile_order(k, n)
    flat = np.empty((nt * kt, F.RING), dtype=tiles.dtype)
    flat[:, F.tile_perm()] = tiles
    return flat.reshape(nt, kt, F.TILE, F.TILE).transpose(0, 2, 1, 3).reshape(n, k)


def windows_to_codes(windows: np.ndarray, k: int, n: int, bits: int) -> np.ndarray:
    """(nt*kt, 256) ring-order windows -> (kt, nt, 16*bits) int16 codes, the native export's layout."""
    kt, nt = F.tile_order(k, n)
    words = F.pack(windows, bits).reshape(nt, kt, -1)               # uint32, (nt, kt, 8*bits)
    u16 = words.view(np.uint16).reshape(nt, kt, 16 * bits)          # little-endian: word j = u16[2j] | u16[2j+1]<<16
    return np.ascontiguousarray(u16.transpose(1, 0, 2)).view(np.int16)
