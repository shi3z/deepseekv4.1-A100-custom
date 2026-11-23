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
    weighted_error: float = float("nan")  # the same, with each input column weighted by its activation power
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


# One sign stream per side, so a shorter side is a prefix of a longer one.  The published file does
# this: its 5120-entry `trellis_pre` signs are the first 5120 of its 17408-entry ones, identical in
# every layer, and its `trellis_post` signs are a second stream of the same kind.  A decoder does not
# care (each tensor carries its own `pre`), but it means the rotated activation `H diag(su) x` is the
# same for every module that consumes it, which a runtime can compute once per layer.
SIGN_STREAM = 1 << 20


def sign_stream(side: str, seed: int = 0, length: int = SIGN_STREAM) -> np.ndarray:
    """The global +-1 stream of one side ("in" or "out"), as a deterministic function of `seed`."""
    if side not in ("in", "out"):
        raise ValueError(f"side must be 'in' or 'out', got {side!r}")
    rng = np.random.default_rng([seed, 0 if side == "in" else 1])
    return np.where(rng.integers(0, 2, size=length).astype(bool), 1.0, -1.0).astype(np.float32)


_STREAMS: dict[tuple[str, int], np.ndarray] = {}


def signs(n: int, side: str, seed: int = 0) -> np.ndarray:
    """The first n entries of a side's sign stream."""
    if n > SIGN_STREAM:
        raise ValueError(f"the sign stream holds {SIGN_STREAM} entries, {n} requested")
    key = (side, int(seed))
    if key not in _STREAMS:
        _STREAMS[key] = sign_stream(side, seed)
    return _STREAMS[key][:n].copy()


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



def _check_words(words: np.ndarray, values: np.ndarray, bits: int, tiles: int = 0) -> None:
    """Assert that packed tile words decode to the grid values the Viterbi chose.

    `words`: (..., 8*bits) uint32; `values`: (T, 256) int16 in ring order.  `tiles` limits the check to
    the first few tiles (0 = all).
    """
    w = words.reshape(-1, 8 * bits)
    v = values.reshape(-1, F.RING)
    if tiles:
        w, v = w[:tiles], v[:tiles]
    want = np.empty_like(v)
    want[:, F.tile_perm()] = v                       # ring order -> row-major tile order
    got = F.decode_tiles(w, bits).reshape(-1, F.RING)
    if not np.array_equal(got, want):
        raise AssertionError("the packed bytes do not decode to the grid the Viterbi chose")

def quantize_matrix(w: np.ndarray, bits: int, rows_block: int | None = None, cols_block: int | None = None,
                    seed: int = 0, fill: float = 0.95, device=None, dtype=None,
                    row_scale: np.ndarray | None = None, tile_batch: int | None = None,
                    kernel: bool | None = None, verify: str = "sample",
                    row_chunk: int | None = None, refit: str = "none",
                    importance: np.ndarray | None = None, importance_clamp: float = 16.0,
                    importance_alpha: float = 0.5) -> Coded:
    """Quantize an (N, K) weight matrix (row = output, column = input, as in a checkpoint).

    `rows_block` / `cols_block`: the Hadamard block of each side, 0 for identity, None for
    `default_block` (`release_block` reproduces the published file's choice instead).  `verify`: "none", "sample" (decode a slice of the packed bytes and compare with the
    Viterbi's own grid) or "full" (decode everything).
    """
    import torch

    w = np.ascontiguousarray(w, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"expected a matrix, got shape {w.shape}")
    n, k = w.shape
    F.tile_order(k, n)
    bits = F.check_bits(bits)
    rb = default_block(n) if rows_block is None else int(rows_block)
    cb = default_block(k) if cols_block is None else int(cols_block)
    su, sv = signs(k, "in", seed), signs(n, "out", seed)
    if importance is not None:                 # diagonal-Hessian weighting, folded into `pre`
        from .imatrix import importance_scale
        h = np.ascontiguousarray(importance, dtype=np.float32)
        if h.shape != (k,):
            raise ValueError(f"importance must have {k} entries, got {h.shape}")
        su = su * importance_scale(h, alpha=importance_alpha, clamp=importance_clamp)
    cuda = device is not None and str(device) != "cpu"
    if kernel is None:
        kernel = cuda

    if cuda:
        from . import fast as FA
        from . import cuda as C
        dev = torch.device(device)
        unit = max(rb, F.TILE)
        if row_chunk is None:                      # keep a pass's working set near 2e8 floats
            row_chunk = unit * max(1, int(2e8 / (k * unit)))
        row_chunk = max(unit, (int(row_chunk) // unit) * unit)
        sut, svt = torch.from_numpy(su).to(dev), torch.from_numpy(sv).to(dev)
        if row_scale is not None:
            rs = torch.from_numpy(np.ascontiguousarray(row_scale, dtype=np.float32)).to(dev)
        elif rb:
            rs = torch.ones(n, dtype=torch.float32, device=dev)
        else:                                      # no row mixing: each row's rms, mean 1
            rms = torch.empty(n, dtype=torch.float32, device=dev)
            for a in range(0, n, row_chunk):
                b = min(a + row_chunk, n)
                rms[a:b] = (torch.from_numpy(w[a:b]).to(dev) ** 2).mean(dim=1).sqrt()
            rs = rms / (rms.mean() if float(rms.mean()) > 0 else 1.0)
            rs = torch.where(rs == 0, torch.ones_like(rs), rs)
        post = svt * rs

        def rotated(a: int, b: int):
            """The rotated target for output rows [a, b).  The row Hadamard is block-diagonal and the
            chunk is a whole number of blocks, so this equals the full matrix's rows [a, b)."""
            x = torch.from_numpy(w[a:b]).to(dev) / post[a:b, None] / sut[None, :]
            return FA.rotate(x, rb, cb)

        sq = torch.zeros(k // F.TILE, dtype=torch.float64, device=dev)
        for a in range(0, n, row_chunk):
            b = min(a + row_chunk, n)
            sq += (rotated(a, b).reshape(b - a, k // F.TILE, F.TILE).to(torch.float64) ** 2).sum(dim=(0, 2))
        block_rms = (sq / (n * F.TILE)).sqrt().to(torch.float32)
        scale = (block_rms / (F.GRID_STD * float(fill))).to(torch.float16)
        scale = torch.where(scale == 0, torch.full_like(scale, float(np.finfo(np.float16).tiny)), scale)
        inv = 1.0 / scale.to(torch.float32).repeat_interleave(F.TILE)[None, :]

        kt, nt = F.tile_order(k, n)
        words = np.empty((nt, kt, 8 * bits), dtype=np.uint32)
        grid_i8 = np.empty((n, k), dtype=np.int8)      # the grid is [-126, 126]
        clipped_n = 0
        for a in range(0, n, row_chunk):
            b = min(a + row_chunk, n)
            grid_target = rotated(a, b) * inv
            clipped_n += int((grid_target.abs() > 126).sum())
            tiles = FA.tiles_of_matrix(grid_target).cpu().numpy()
            del grid_target
            windows, values = (C.quantize_tiles(tiles, bits, device=device) if kernel else
                               V.quantize_tiles(tiles, bits, device=device,
                                                **({} if dtype is None else {"dtype": dtype})))
            del tiles
            chunk_words = FA.pack_windows(windows, bits, device=dev).reshape(
                (b - a) // F.TILE, kt, 8 * bits)
            words[a // F.TILE:b // F.TILE] = chunk_words
            if verify != "none":
                _check_words(chunk_words, values, bits, 0 if verify == "full" else 64)
            del chunk_words
            grid_i8[a:b] = FA.matrix_of_tiles(
                torch.from_numpy(values.astype(np.float32)).to(dev), k, b - a).to(torch.int8).cpu().numpy()
        clipped = clipped_n / float(n) / k

        hw = (torch.from_numpy(np.ascontiguousarray(importance, dtype=np.float32)).to(dev)
              if importance is not None else None)

        def pass_over(stats: str):
            """One pass over the row chunks: returns (err_sq, w_sq) and, for `stats`, the least-squares
            numerators and denominators of the per-row ("post") or per-column ("su") rescale."""
            err_sq = w_sq = 0.0
            num = torch.zeros(n if stats == "post" else k, dtype=torch.float64, device=dev)
            den = torch.zeros_like(num)
            for a in range(0, n, row_chunk):
                b = min(a + row_chunk, n)
                grid = torch.from_numpy(grid_i8[a:b]).to(dev).to(torch.float32)
                hat = FA.dequantize(grid, scale, sut, post[a:b], rb, cb)
                orig = torch.from_numpy(w[a:b]).to(dev)
                err_sq += float(((hat - orig) ** 2).sum())
                w_sq += float((orig ** 2).sum())
                if stats == "post":   # weighted by the activation power, when it is known
                    wj = hw[None, :] if hw is not None else 1.0
                    num[a:b] = (orig * hat * wj).sum(dim=1).to(torch.float64)
                    den[a:b] = (hat * hat * wj).sum(dim=1).to(torch.float64)
                elif stats == "su":
                    num += (orig * hat).sum(dim=0).to(torch.float64)
                    den += (hat * hat).sum(dim=0).to(torch.float64)
                elif stats == "weighted" and hw is not None:
                    num[:k] += (((hat - orig) ** 2).sum(dim=0) * hw).to(torch.float64)
                    den[:k] += ((orig ** 2).sum(dim=0) * hw).to(torch.float64)
                del grid, hat, orig
            return err_sq, w_sq, num, den

        # Scale fine-tuning: the reconstruction is linear in post (per output row) and in su (per input
        # column), so each has a closed-form least-squares optimum given the codes.  The published file
        # uses neither (FINDINGS.md section 6); one pass of each is free accuracy, but refitting su
        # costs the shared input rotation, so "post" is the default.
        for which in ({"post": ["post"], "su": ["su"], "both": ["post", "su"]}.get(refit, [])):
            _, _, num, den = pass_over(which)
            ratio = torch.where(den > 0, num / den.clamp(min=1e-30), torch.ones_like(den)).to(torch.float32)
            if which == "post":
                post = post * ratio
            else:
                sut = sut * ratio
        err_sq, w_sq, wnum, wden = pass_over("weighted" if importance is not None else "none")
        rel = (err_sq / w_sq) ** 0.5 if w_sq > 0 else 0.0
        weighted = (float(wnum.sum() / wden.sum().clamp(min=1e-30)) ** 0.5
                    if importance is not None else float("nan"))
        rs = post / svt                               # post = sv * row_scale, and sv stays the signs
        su = sut.cpu().numpy().astype(np.float32)
        scale, su_out, rs_out = scale.cpu().numpy(), su, rs.cpu().numpy().astype(np.float32)
        del post, sut, svt, rs, grid_i8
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
        words = F.pack(windows, bits).reshape(*F.tile_order(k, n)[::-1], 8 * bits)
        su_out, rs_out = su, rs
        rel = float("nan")
        weighted = float("nan")

    kt, nt = F.tile_order(k, n)
    u16 = words.reshape(nt, kt, -1).view(np.uint16).reshape(nt, kt, 16 * bits)
    codes = np.ascontiguousarray(u16.transpose(1, 0, 2)).view(np.int16)
    coded = Coded(bits=bits, k=k, n=n, trellis=codes, block_scale=scale, su=su_out, sv=sv,
                  row_scale=rs_out, clipped=clipped, weighted_error=weighted,
                  record={"bits": bits, "rows": side_name(rb), "cols": side_name(cb)})

    if verify != "none" and not cuda:
        _check_words(words, values, bits, 0 if verify == "full" else 64)
    if not np.isfinite(rel):
        rel = float(np.linalg.norm(reconstruct(coded) - w) / max(np.linalg.norm(w), 1e-30))
    coded.rel_error = rel
    return coded


def reconstruct(coded: Coded) -> np.ndarray:
    """The (N, K) matrix a NariQ decoder will produce from this module (NumPy, the fork's own order)."""
    return F.dequantize(coded.bytes_(), coded.k, coded.n, coded.bits, coded.block_scale,
                        coded.su, coded.post, coded.descriptor())
