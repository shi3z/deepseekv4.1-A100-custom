"""Phase 1: the NariQ v1 coded-tensor format, against nari-llama.cpp's own decoder.

Every check that can be made against the fork is: `nariq.format` is only useful if the bytes it
produces are the bytes `ggml_trellis_decode_rows` / `ggml_trellis_dequantize` expect, so the oracle
is the C library itself rather than a second NumPy implementation.
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from nariq import format as F           # noqa: E402
from nariq.oracle import Oracle         # noqa: E402

BITS = range(F.BITS_MIN, F.BITS_MAX + 1)


class TestCodebook(unittest.TestCase):
    def test_range_and_moments(self):
        cb = F.codebook()
        self.assertEqual(cb.dtype, np.int16)
        self.assertEqual(cb.shape, (65536,))
        self.assertGreaterEqual(cb.min(), -126)
        self.assertLessEqual(cb.max(), 126)
        # four independent 6-bit fields: mean 0, variance 4 * (2^12 - 1) / 12
        self.assertAlmostEqual(float(cb.mean()), 0.0, delta=0.2)
        self.assertAlmostEqual(float(cb.std()), F.GRID_STD, delta=0.05)

    def test_not_the_exl3_mul1_codebook(self):
        """EXL3's mul1 sums whole bytes; NariQ sums their top 6 bits.  Scaled, they are not the same map."""
        x = (np.arange(65536, dtype=np.uint64) * F.MUL) & np.uint64(0xFFFFFFFF)
        bsum = sum(((x >> np.uint64(s)) & np.uint64(0xFF)).astype(np.int64) for s in (0, 8, 16, 24))
        mul1 = (bsum - 510) / 147.7                     # EXL3's unit-variance value
        nariq = F.codebook().astype(np.float64) / F.GRID_STD
        self.assertGreater(np.abs(mul1 - nariq).max(), 0.01)
        self.assertGreater(np.corrcoef(mul1, nariq)[0, 1], 0.99)   # the same sum, coarsened


class TestBitstream(unittest.TestCase):
    def test_pack_unpack_roundtrip(self):
        rng = np.random.default_rng(1)
        for bits in BITS:
            new = rng.integers(0, 1 << bits, size=(64, F.RING), dtype=np.uint16)
            states = F.states_of_bits(new, bits)
            self.assertTrue(F.is_tail_biting(states, bits), bits)
            words = F.pack(states, bits)
            self.assertEqual(words.shape, (64, F.words_per_tile(bits)))
            np.testing.assert_array_equal(F.unpack(words, bits), states, f"bits={bits}")

    def test_unpack_pack_roundtrip(self):
        rng = np.random.default_rng(2)
        for bits in BITS:
            words = rng.integers(0, 1 << 32, size=(32, F.words_per_tile(bits)), dtype=np.uint32)
            states = F.unpack(words, bits)
            self.assertTrue(F.is_tail_biting(states, bits), bits)   # every bit pattern is a valid ring
            np.testing.assert_array_equal(F.pack(states, bits), words, f"bits={bits}")

    def test_window_overlap(self):
        """A window's top 16 - bits bits are the previous window's low bits: the tail-biting constraint."""
        for bits in BITS:
            starts = F.window_starts(bits)
            total = F.RING * bits
            self.assertTrue(np.all((starts + 16) % total == ((np.arange(F.RING) + 1) * bits) % total))


class TestAgainstOracle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.o = Oracle()

    def test_decode_grid_random_bytes(self):
        rng = np.random.default_rng(3)
        for bits in BITS:
            for k, n in ((16, 16), (32, 48), (128, 64)):
                data = rng.integers(0, 256, size=k * n * bits // 8, dtype=np.uint8)
                want = self.o.decode_rows(data, k, n, bits)
                got = F.decode_grid(data, k, n, bits).astype(np.float32)
                np.testing.assert_array_equal(got, want, f"bits={bits} K={k} N={n}")

    def test_decode_rows_with_s16_and_row_window(self):
        rng = np.random.default_rng(4)
        k, n, bits = 64, 64, 3
        data = rng.integers(0, 256, size=k * n * bits // 8, dtype=np.uint8)
        s16 = rng.normal(0, 0.01, size=k // F.TILE).astype(np.float16)
        want = self.o.decode_rows(data, k, n, bits, s16)
        np.testing.assert_array_equal(F.decode_rows(data, k, n, bits, s16), want)
        # a row window: rows [32, 48) of the same tensor
        window = self.o.decode_rows(data, k, n, bits, s16, n0=32, n_rows=16)
        np.testing.assert_array_equal(window, want[32:48])

    def test_encode_decode_tiles_roundtrip(self):
        """decode_tiles(encode_tiles(states)) is the identity on tile-order states."""
        rng = np.random.default_rng(5)
        for bits in BITS:
            new = rng.integers(0, 1 << bits, size=(8, F.RING), dtype=np.uint16)
            ring_states = F.states_of_bits(new, bits)
            tiles = np.empty_like(ring_states)
            tiles[:, F.tile_perm()] = ring_states
            words = F.encode_tiles(tiles.reshape(-1, 16, 16), bits)
            np.testing.assert_array_equal(F.unpack(words, bits), ring_states, f"bits={bits}")
            grid = F.decode_tiles(words, bits).reshape(-1, F.RING)
            np.testing.assert_array_equal(grid, F.codebook()[tiles.astype(np.int64)], f"bits={bits}")

    def test_rht(self):
        rng = np.random.default_rng(6)
        for block in (2, 4, 16, 128, 1024):
            v = rng.normal(size=4 * block).astype(np.float32)
            np.testing.assert_array_equal(F.rht(v, block), self.o.rht(v, block))
        # orthogonal and symmetric: its own inverse
        v = rng.normal(size=256).astype(np.float32)
        np.testing.assert_allclose(F.rht(F.rht(v, 128), 128), v, atol=1e-5)

    def test_rht_2d_last_axis(self):
        rng = np.random.default_rng(7)
        m = rng.normal(size=(5, 128)).astype(np.float32)
        got = F.rht(m, 128)
        for i in range(m.shape[0]):
            np.testing.assert_array_equal(got[i], self.o.rht(m[i], 128))

    def test_hadfull_m(self):
        for length in (1, 2, 16, 12, 24, 20, 80, 68, 136, 1024, 15488, 15616, 5120, 17408):
            self.assertEqual(F.hadfull_m(length), self.o.hadfull_m(length), length)

    def test_hadfull(self):
        rng = np.random.default_rng(8)
        for length in (16, 24, 48, 80, 136, 272):
            if F.hadfull_m(length) == 0:
                continue
            v = rng.normal(size=length).astype(np.float32)
            for inverse in (False, True):
                np.testing.assert_allclose(F.hadfull(v, inverse), self.o.hadfull(v, inverse),
                                           rtol=1e-5, atol=1e-5, err_msg=f"{length} inverse={inverse}")
            # forward then inverse is the identity
            np.testing.assert_allclose(F.hadfull(F.hadfull(v, False), True), v, rtol=1e-4, atol=1e-4)

    def test_paley_orthogonal(self):
        for m in (12, 20, 68):
            h = F.paley(m)
            np.testing.assert_array_equal(np.unique(np.abs(h)), np.array([1.0], dtype=np.float32))
            np.testing.assert_allclose(h @ h.T, m * np.eye(m), atol=1e-4)

    def test_dequantize(self):
        rng = np.random.default_rng(9)
        cases = [
            # (K, N, bits, rows_kind, rows_block, cols_kind, cols_block)
            (64, 64, 2, 1, 64, 1, 64),
            (128, 48, 3, 0, 0, 1, 128),       # ssm_alpha's shape of descriptor in the release
            (160, 64, 4, 1, 64, 1, 32),
            (128, 80, 2, 2, 0, 1, 128),       # whole-slice rows
            (80, 64, 2, 1, 64, 2, 0),         # whole-slice columns
        ]
        for k, n, bits, rk, rb, ck, cbk in cases:
            desc = F.descriptor(n, k, rk, rb, ck, cbk)
            self.assertTrue(self.o.desc_supported(k, n, desc), desc)
            data = rng.integers(0, 256, size=k * n * bits // 8, dtype=np.uint8)
            s16 = np.abs(rng.normal(0, 0.01, size=k // 16)).astype(np.float16)
            pre = rng.choice([-1.0, 1.0], size=k).astype(np.float32)
            post = rng.normal(0, 0.5, size=n).astype(np.float32)
            want = self.o.dequantize(data, k, n, bits, s16, pre, post, desc)
            got = F.dequantize(data, k, n, bits, s16, pre, post, desc)
            np.testing.assert_allclose(got, want, rtol=2e-4, atol=2e-4 * np.abs(want).max(),
                                       err_msg=f"K={k} N={n} bits={bits} desc={desc}")

    def test_dequantize_with_gathers(self):
        rng = np.random.default_rng(10)
        k, n, bits = 64, 32, 3
        desc = F.descriptor(n, k, 1, 32, 1, 64)
        data = rng.integers(0, 256, size=k * n * bits // 8, dtype=np.uint8)
        s16 = np.abs(rng.normal(0, 0.01, size=k // 16)).astype(np.float16)
        pre = rng.choice([-1.0, 1.0], size=k).astype(np.float32)
        post = rng.normal(0, 0.5, size=n).astype(np.float32)
        pin = rng.permutation(k).astype(np.int32)
        pout = rng.permutation(n).astype(np.int32)
        want = self.o.dequantize(data, k, n, bits, s16, pre, post, desc, pin, pout)
        got = F.dequantize(data, k, n, bits, s16, pre, post, desc, pin, pout)
        np.testing.assert_allclose(got, want, rtol=2e-4, atol=2e-4 * np.abs(want).max())


class TestConverterLayout(unittest.TestCase):
    """codes_to_bytes must match what conversion/trellis.py writes from a native export."""

    def test_codes_to_bytes_is_output_tile_major(self):
        rng = np.random.default_rng(11)
        bits, kt, nt = 3, 4, 5
        k, n = 16 * kt, 16 * nt
        codes = rng.integers(-32768, 32768, size=(kt, nt, 16 * bits), dtype=np.int16)
        raw = F.codes_to_bytes(codes, bits)
        self.assertEqual(raw.shape, (n, k * bits // 8))                # the GGUF tensor's byte shape
        self.assertEqual(raw.nbytes, k * n * bits // 8)
        # tile (i, J) of the decoder is codes[i, J]
        words = F.bytes_to_words(raw, k, n, bits)
        for i in range(kt):
            for jj in range(nt):
                expect = codes[i, jj].view(np.uint16).astype(np.uint32)
                got = words[jj, i]
                np.testing.assert_array_equal(got, expect[0::2] | (expect[1::2] << 16), f"tile {i},{jj}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
