"""The NariQ v1 coded-tensor format, in NumPy.

Everything here is a re-implementation of what `ggml/src/ggml-trellis.cpp` in nari-llama.cpp does when it
reads a coded tensor, written so the encoder can produce bytes that fork decodes bit-exactly:

  * `codebook()`      the 16-bit state -> integer grid map of `ggml_trellis_decode_rows`
  * `tile_perm()`     ring position -> (row, column) inside a 16x16 tile
  * `pack`/`unpack`   the tail-biting bitstream of one tile
  * `decode_tiles`    codes -> the integer grid, i.e. `ggml_trellis_decode_rows` without the s16 scale
  * `rht`/`hadfull`   the side transforms (descriptor kinds 1 and 2)
  * `dequantize`      codes + side tensors -> the dense F32 matrix, i.e. `ggml_trellis_dequantize`

Conventions follow FORMAT.md: a coded matrix has N output rows and K input columns, GGML shape [K, N], and
`W = P_out diag(post) T_rows^T W_hat T_cols diag(pre) P_in` with `W_hat = grid * s16`.

The grid is NOT the EXL3 mul1 codebook.  Both multiply the state by 0x83DCD12D, but EXL3 sums the four whole
bytes of the product and maps the sum to fp16 (a unit-variance codebook), while NariQ sums the four bytes'
top 6 bits and subtracts 126, giving the integers [-126, 126] its INT8 kernels multiply directly.
"""

from __future__ import annotations

import numpy as np

MUL = np.uint64(0x83DCD12D)          # the state multiplier, shared with EXL3's mul1 codebook
BITS_MIN, BITS_MAX = 1, 6            # GGML_TYPE_TRL1 .. TRL6
TILE = 16                            # both tile dimensions; K and N must be multiples of it
RING = TILE * TILE                   # 256 ring positions per tile
GRID_STD = float(np.sqrt(4 * (64 * 64 - 1) / 12))   # 36.9492: std of the grid over uniform states


def ggml_type(bits: int) -> int:
    """The fork's GGML type id of a bitrate (TRL1..TRL6 are 44..49)."""
    check_bits(bits)
    return 43 + bits


def check_bits(bits: int) -> int:
    if not (BITS_MIN <= bits <= BITS_MAX and int(bits) == bits):
        raise ValueError(f"bits must be an integer in {BITS_MIN}..{BITS_MAX}, got {bits!r}")
    return int(bits)


def codebook() -> np.ndarray:
    """(65536,) int16: the grid value of every 16-bit trellis state.

    `x = state * 0x83DCD12D; v = ((x >> 2) & 63) + ((x >> 10) & 63) + ((x >> 18) & 63) + ((x >> 26) & 63) - 126`
    """
    x = (np.arange(65536, dtype=np.uint64) * MUL) & np.uint64(0xFFFFFFFF)
    v = np.zeros(65536, dtype=np.int64)
    for shift in (2, 10, 18, 26):
        v += ((x >> np.uint64(shift)) & np.uint64(63)).astype(np.int64)
    return (v - 126).astype(np.int16)


_CODEBOOK = codebook()


def tile_perm() -> np.ndarray:
    """(256,) int64: ring position p holds the tile element `tile_perm()[p]` in row-major 16x16 order.

    This is exllamav3's tensor-core fragment order, transposed: NariQ's row indexes the output (N) and its
    column the input (K), where an EXL3 tile element is (input row, output column).
    """
    p = np.arange(RING)
    a, j = p >> 3, p & 7
    row = (a >> 2) + 8 * ((j >> 2) & 1)
    col = 2 * (a & 3) + (j & 1) + 8 * ((j >> 1) & 1)
    return row * TILE + col


_PERM = tile_perm()
_PERM_INV = np.argsort(_PERM)


def words_per_tile(bits: int) -> int:
    """uint32 words of one tile's ring: 256 * bits bits."""
    return 8 * check_bits(bits)


def window_starts(bits: int) -> np.ndarray:
    """(256,) the ring bit offset of each position's 16-bit window (its first bit), MSB first."""
    bits = check_bits(bits)
    total = RING * bits
    return (((np.arange(RING) + 1) * bits - 16) % total).astype(np.int64)


def _ring_bits(words: np.ndarray, bits: int) -> np.ndarray:
    """(T, nw) uint32 words -> (T, 256 * bits) uint8 ring bits, ring bit 0 at the MSB of word 0."""
    be = np.ascontiguousarray(words.astype("<u4")).astype(">u4").view(np.uint8)
    return np.unpackbits(be.reshape(words.shape[0], -1), axis=1)


def unpack(words: np.ndarray, bits: int, chunk: int = 1 << 16) -> np.ndarray:
    """(T, nw) uint32 tile words -> (T, 256) uint16 states in ring order.

    State p is ring bits [S(p) - 16, S(p)) with S(p) = (p + 1) * bits, read MSB first and wrapped: its low
    `bits` bits are position p's own, the rest are the previous windows' (tail-biting).

    Chunked over tiles: the gather below is 256 x 16 bytes per tile, so a whole embedding matrix
    (5 million tiles) would be 20 GiB of uint8 and four times that once widened.
    """
    bits = check_bits(bits)
    words = np.atleast_2d(np.asarray(words))
    if words.shape[1] != words_per_tile(bits):
        raise ValueError(f"{bits}-bit tiles have {words_per_tile(bits)} words, got {words.shape[1]}")
    total = RING * bits
    pos = (window_starts(bits)[:, None] + np.arange(16)[None, :]) % total      # (256, 16), MSB first
    weight = (1 << np.arange(15, -1, -1)).astype(np.uint32)
    out = np.empty((words.shape[0], RING), dtype=np.uint16)
    for i in range(0, words.shape[0], chunk):
        bitstream = _ring_bits(words[i:i + chunk], bits)
        out[i:i + chunk] = (bitstream[:, pos].astype(np.uint32) * weight).sum(axis=-1).astype(np.uint16)
    return out


def pack(states: np.ndarray, bits: int) -> np.ndarray:
    """(T, 256) uint16 states in ring order -> (T, nw) uint32 tile words.

    Only the low `bits` bits of each state are stored; a tail-biting ring (see `is_tail_biting`) is the only
    input for which `unpack(pack(s)) == s`.
    """
    bits = check_bits(bits)
    states = np.atleast_2d(np.asarray(states)).astype(np.uint32) & np.uint32(0xFFFF)
    if states.shape[1] != RING:
        raise ValueError(f"a tile has {RING} ring positions, got {states.shape[1]}")
    total = RING * bits
    out = np.zeros((states.shape[0], total), dtype=np.uint8)
    for b in range(bits):                                   # position p's own bits land at [p*bits, (p+1)*bits)
        out[:, b::bits] = (states >> np.uint32(bits - 1 - b)) & np.uint32(1)
    be = np.packbits(out, axis=1).reshape(states.shape[0], -1, 4)
    return np.ascontiguousarray(be).view(">u4").astype("<u4").reshape(states.shape[0], -1)


def is_tail_biting(states: np.ndarray, bits: int) -> bool:
    """Whether every state's top 16 - bits bits are the previous state's low 16 - bits bits, circularly."""
    bits = check_bits(bits)
    s = np.atleast_2d(np.asarray(states)).astype(np.uint32) & np.uint32(0xFFFF)
    prev = np.roll(s, 1, axis=1)
    return bool(np.all((s >> np.uint32(bits)) == (prev & np.uint32((1 << (16 - bits)) - 1))))


def states_of_bits(new_bits: np.ndarray, bits: int) -> np.ndarray:
    """(T, 256) per-position code words (low `bits` bits used) -> the tail-biting states they generate.

    state[p] = (state[p - 1] << bits | new_bits[p]) & 0xFFFF, circular.  Reaching the fixed point needs
    ceil(16 / bits) wraps, so this runs that many sweeps.
    """
    bits = check_bits(bits)
    nb = np.atleast_2d(np.asarray(new_bits)).astype(np.uint32) & np.uint32((1 << bits) - 1)
    s = np.zeros_like(nb)
    for _ in range(-(-16 // bits) + 1):
        prev = np.roll(s, 1, axis=1)
        s = ((prev << np.uint32(bits)) | nb) & np.uint32(0xFFFF)
    return s.astype(np.uint16)


def decode_tiles(words: np.ndarray, bits: int) -> np.ndarray:
    """(T, nw) uint32 tile words -> (T, 16, 16) int16 grid tiles, row-major (row = output, column = input)."""
    vals = _CODEBOOK[unpack(words, bits).astype(np.int64)]                      # (T, 256) ring order
    tiles = np.empty_like(vals)
    tiles[:, _PERM] = vals
    return tiles.reshape(-1, TILE, TILE)


def encode_tiles(tiles: np.ndarray, bits: int) -> np.ndarray:
    """(T, 16, 16) ring-order inverse of `decode_tiles`: states -> words, for states already in tile order."""
    states = np.asarray(tiles).reshape(-1, RING)[:, _PERM]
    return pack(states, bits)


def tile_order(k: int, n: int) -> tuple[int, int]:
    """(K/16, N/16) after checking the dimensions."""
    if k % TILE or n % TILE or k <= 0 or n <= 0:
        raise ValueError(f"K and N must be positive multiples of {TILE}, got K={k}, N={n}")
    return k // TILE, n // TILE


def codes_to_bytes(codes: np.ndarray, bits: int) -> np.ndarray:
    """(K/16, N/16, 16*bits) int16 native-export codes -> the GGUF tensor's bytes, output-tile-major.

    This is what `conversion/trellis.py` writes: transpose to (nt, kt, words) and view the int16 as bytes.
    """
    c = np.asarray(codes)
    kt, nt, w = c.shape
    if w != 16 * check_bits(bits):
        raise ValueError(f"{bits}-bit tiles have {16 * bits} int16 words, got {w}")
    raw = np.ascontiguousarray(c.astype(np.int16).transpose(1, 0, 2)).view(np.uint8)
    return raw.reshape(nt * TILE, kt * bits * 2)


def bytes_to_words(data: np.ndarray, k: int, n: int, bits: int) -> np.ndarray:
    """A coded tensor's bytes -> (N/16, K/16, nw) uint32 tile words, i.e. tile (J, i) of the decoder."""
    kt, nt = tile_order(k, n)
    expect = kt * nt * words_per_tile(bits) * 4
    buf = np.ascontiguousarray(data).view(np.uint8).reshape(-1)
    if buf.size != expect:
        raise ValueError(f"a {bits}-bit {k}x{n} tensor is {expect} bytes, got {buf.size}")
    return buf.view("<u4").reshape(nt, kt, words_per_tile(bits))


def decode_grid(data: np.ndarray, k: int, n: int, bits: int) -> np.ndarray:
    """A coded tensor's bytes -> (N, K) int16 integer grid: `ggml_trellis_decode_rows` with s16 = 1."""
    kt, nt = tile_order(k, n)
    words = bytes_to_words(data, k, n, bits)
    tiles = decode_tiles(words.reshape(nt * kt, -1), bits).reshape(nt, kt, TILE, TILE)
    return tiles.transpose(0, 2, 1, 3).reshape(n, k)


def decode_rows(data: np.ndarray, k: int, n: int, bits: int, s16: np.ndarray | None) -> np.ndarray:
    """`ggml_trellis_decode_rows`: the grid scaled by the per-16-input-block scale, as float32."""
    grid = decode_grid(data, k, n, bits).astype(np.float32)
    if s16 is None:
        return grid
    s = np.asarray(s16, dtype=np.float16).astype(np.float32)
    if s.shape != (k // TILE,):
        raise ValueError(f"s16 must have K/16 = {k // TILE} entries, got {s.shape}")
    return grid * np.repeat(s, TILE)[None, :]


# ---- side transforms (descriptor kinds 1 and 2) ----------------------------------------------------------

def _fwht(u: np.ndarray, block: int, c: float) -> np.ndarray:
    """Normalised Sylvester butterflies on the last axis in blocks of `block`, then one multiply by c."""
    shape = u.shape
    v = u.reshape(-1, shape[-1] // block, block).astype(np.float32, copy=True)
    h = 1
    while h < block:
        v = v.reshape(v.shape[0], v.shape[1], -1, 2, h)
        a, b = v[:, :, :, 0, :].copy(), v[:, :, :, 1, :].copy()
        v[:, :, :, 0, :], v[:, :, :, 1, :] = a + b, a - b
        v = v.reshape(v.shape[0], v.shape[1], block)
        h *= 2
    return (v * np.float32(c)).reshape(shape)


def rht(v: np.ndarray, block: int) -> np.ndarray:
    """`ggml_trellis_rht` on the last axis: the normalised block Sylvester Hadamard (kind 1).

    Symmetric and orthogonal, so it is its own inverse up to float32 rounding.
    """
    n = v.shape[-1]
    if block < 2 or block & (block - 1) or n % block:
        raise ValueError(f"rht needs a power-of-two block >= 2 dividing {n}, got {block}")
    return _fwht(v, block, float(np.float32(block ** -0.5)))


def paley(m: int) -> np.ndarray:
    """H_m for m in 12, 20, 68: I + S with S[0][j>0] = 1, S[j>0][0] = -1, S[i][j] = chi(j - i) mod m - 1."""
    if m not in (12, 20, 68):
        raise ValueError(f"no Paley matrix of order {m}")
    q = m - 1
    squares = {(i * i) % q for i in range(1, q)}
    chi = np.array([0 if d == 0 else (1 if d % q in squares else -1) for d in range(q)], dtype=np.int64)
    h = np.zeros((m, m), dtype=np.int64)
    h[0, 1:] = 1
    h[1:, 0] = -1
    idx = np.arange(1, m)
    h[1:, 1:] = chi[(idx[None, :] - idx[:, None]) % q]
    return (h + np.eye(m, dtype=np.int64)).astype(np.float32)


def hadfull_m(length: int) -> int:
    """The leading factor m of a whole-slice Hadamard of this length, or 0: length = m * 2^j."""
    for b in (1, 12, 20, 68):
        q, r = divmod(length, b)
        if length >= b and r == 0 and q > 0 and (q & (q - 1)) == 0:
            return b
    return 0


def hadfull(v: np.ndarray, inverse: bool) -> np.ndarray:
    """`ggml_trellis_hadfull_slice` for one slice (kind 2, shards = 1, one part) on the last axis."""
    length = v.shape[-1]
    m = hadfull_m(length)
    if m == 0:
        raise ValueError(f"no whole-slice Hadamard of length {length}")
    run = length // m
    c_run, c_m = float(np.float32(run ** -0.5)), float(np.float32(m ** -0.5))
    if m == 1:
        return _fwht(v, length, c_run)
    h = paley(m)
    if not inverse:
        a = _fwht(v, run, c_run).reshape(*v.shape[:-1], m, run)
        return (np.einsum("ab,...br->...ar", h, a) * np.float32(c_m)).reshape(v.shape)
    a = v.reshape(*v.shape[:-1], m, run)
    b = (np.einsum("ba,...br->...ar", h, a) * np.float32(c_m)).reshape(v.shape)
    return _fwht(b, run, c_run)


# ---- descriptors ----------------------------------------------------------------------------------------

def descriptor(n: int, k: int, rows_kind: int, rows_block: int, cols_kind: int, cols_block: int,
               parts: list[int] | None = None) -> list[int]:
    """[rows_kind, rows_block, rows_shards, cols_kind, cols_block, cols_shards, nparts, parts...]."""
    parts = [int(n)] if parts is None else [int(p) for p in parts]
    if sum(parts) != n or not 1 <= len(parts) <= 8:
        raise ValueError(f"row parts {parts} do not split N={n}")
    return [int(rows_kind), int(rows_block), 1, int(cols_kind), int(cols_block), 1, len(parts), *parts]


def side_transform(v: np.ndarray, kind: int, block: int, inverse: bool) -> np.ndarray:
    """One side of a coded linear on the last axis: T (or T^T when `inverse`).  Kinds 0 and 1 are symmetric."""
    if kind == 0:
        return np.asarray(v, dtype=np.float32)
    if kind == 1:
        return rht(v, block)
    if kind == 2:
        return hadfull(v, inverse)
    raise ValueError(f"unknown side kind {kind}")


def dequantize(data: np.ndarray, k: int, n: int, bits: int, s16: np.ndarray, pre: np.ndarray,
               post: np.ndarray, desc: list[int], pin: np.ndarray | None = None,
               pout: np.ndarray | None = None) -> np.ndarray:
    """`ggml_trellis_dequantize`: the dense (N, K) float32 weight of a coded linear.

    W = P_out diag(post) T_rows^T W_hat T_cols diag(pre) P_in.  Shards and fused parts are not implemented
    here (NariQ v1 releases use neither); kinds 0 and 1 and a single part cover them.
    """
    if len(desc) != 7 + desc[6]:
        raise ValueError(f"descriptor of {len(desc)} entries with nparts={desc[6]}")
    if desc[2] != 1 or desc[5] != 1 or desc[6] != 1:
        raise NotImplementedError("sharded or multi-part sides are not implemented in format.dequantize")
    w = decode_rows(data, k, n, bits, s16)                                 # (N, K)
    w = side_transform(w, desc[3], desc[4], inverse=True)                  # rows of W_hat: (w T_cols)
    w = w * np.asarray(pre, dtype=np.float32)[None, :]
    if pin is not None:
        out = np.zeros_like(w)
        np.add.at(out.T, np.asarray(pin, dtype=np.int64), w.T)             # x_used[j] = x[pin[j]]
        w = out
    w = side_transform(w.T, desc[0], desc[1], inverse=True).T              # T_rows^T down the columns
    w = w * np.asarray(post, dtype=np.float32)[:, None]
    if pout is not None:
        w = w[np.asarray(pout, dtype=np.int64)]
    return w
