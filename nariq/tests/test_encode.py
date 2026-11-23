"""Phases 2-4 and 6: the tail-biting Viterbi and the matrix encoder.

The closed loop is the point: quantize -> pack -> hand the bytes to the fork's own decoder -> get back
exactly the grid the Viterbi chose, and a dense matrix that matches our own reconstruction.

CUDA tests (the kernel adapted from exllamav3) run only when NARIQ_TEST_CUDA=1, so a test run never
allocates on whichever GPU happens to be device 0:

    CUDA_VISIBLE_DEVICES=4 NARIQ_TEST_CUDA=1 python -m unittest discover -s nariq/tests -v
"""

import os
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from nariq import encode as E       # noqa: E402
from nariq import format as F       # noqa: E402
from nariq import viterbi as V      # noqa: E402
from nariq.oracle import Oracle     # noqa: E402

CUDA = os.environ.get("NARIQ_TEST_CUDA") == "1"
cuda_only = unittest.skipUnless(CUDA, "set NARIQ_TEST_CUDA=1 (and CUDA_VISIBLE_DEVICES) to run")


def gaussian_tiles(t: int, bits_seed: int, std: float = F.GRID_STD) -> np.ndarray:
    rng = np.random.default_rng(bits_seed)
    return (rng.normal(0.0, std, size=(t, F.RING))).astype(np.float32)


class TestViterbi(unittest.TestCase):
    def test_output_is_a_valid_ring(self):
        for bits in range(1, 7):
            windows, values = V.quantize_tiles(gaussian_tiles(4, bits), bits, device="cpu")
            self.assertTrue(F.is_tail_biting(windows, bits), bits)
            np.testing.assert_array_equal(values, F.codebook()[windows.astype(np.int64)])
            # the packed tile decodes to exactly those windows
            np.testing.assert_array_equal(F.unpack(F.pack(windows, bits), bits), windows)

    def test_rate_distortion(self):
        """A trellis quantizer on Gaussian data should land near 2^-bits; anything far off is a bug."""
        for bits in range(1, 6):
            tgt = gaussian_tiles(32, 100 + bits)
            _, values = V.quantize_tiles(tgt, bits, device="cpu")
            rel = np.linalg.norm(values - tgt) / np.linalg.norm(tgt)
            self.assertLess(rel, 1.15 * 2.0 ** -bits, f"bits={bits} rel={rel}")

    def test_beats_scalar_quantization(self):
        """The whole point of a trellis: at 2 bits it must beat the best 4-level scalar quantizer.

        Lloyd-Max for a unit Gaussian at 2 bits has levels +-0.4528, +-1.510 and MSE 0.117522, i.e. a
        relative error of 0.3428.  The trellis should be clearly below that.
        """
        tgt = gaussian_tiles(16, 7)
        _, values = V.quantize_tiles(tgt, 2, device="cpu")
        trellis = float(np.linalg.norm(values - tgt) / np.linalg.norm(tgt))
        levels = np.array([-1.510, -0.4528, 0.4528, 1.510]) * F.GRID_STD
        scalar = levels[np.abs(tgt[..., None] - levels).argmin(axis=-1)]
        scalar_rel = float(np.linalg.norm(scalar - tgt) / np.linalg.norm(tgt))
        self.assertAlmostEqual(scalar_rel, 0.3428, delta=0.01)
        self.assertLess(trellis, 0.9 * scalar_rel, f"trellis {trellis} vs scalar {scalar_rel}")

    def test_tile_roundtrip_helpers(self):
        rng = np.random.default_rng(8)
        g = rng.integers(-126, 127, size=(48, 32)).astype(np.int16)
        tiles = V.tiles_of_matrix(g)
        self.assertEqual(tiles.shape, (3 * 2, F.RING))
        np.testing.assert_array_equal(V.matrix_of_tiles(tiles, 32, 48), g)

    def test_windows_to_codes_matches_decode(self):
        """windows -> codes -> bytes -> ggml decode must return the Viterbi's own grid values."""
        o = Oracle()
        rng = np.random.default_rng(9)
        k, n, bits = 32, 48, 3
        tgt = (rng.normal(0, F.GRID_STD, size=(n, k))).astype(np.float32)
        tiles = V.tiles_of_matrix(tgt)
        windows, values = V.quantize_tiles(tiles, bits, device="cpu")
        codes = V.windows_to_codes(windows, k, n, bits)
        data = F.codes_to_bytes(codes, bits)
        grid = V.matrix_of_tiles(values, k, n)
        np.testing.assert_array_equal(F.decode_grid(data, k, n, bits), grid)
        np.testing.assert_array_equal(o.decode_rows(data, k, n, bits), grid.astype(np.float32))


class TestEncodeMatrix(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.o = Oracle()

    def check(self, w, bits, **kw):
        coded = E.quantize_matrix(w, bits, device=kw.pop("device", "cpu"), **kw)
        want = self.o.dequantize(coded.bytes_(), coded.k, coded.n, coded.bits, coded.block_scale,
                                 coded.su, coded.post, coded.descriptor())
        np.testing.assert_array_equal(E.reconstruct(coded), want)       # our dequantize is the fork's
        self.assertTrue(self.o.desc_supported(coded.k, coded.n, coded.descriptor()))
        return coded

    def test_square_gaussian(self):
        rng = np.random.default_rng(10)
        w = rng.normal(0, 0.02, size=(64, 64)).astype(np.float32)
        for bits in (2, 3):
            coded = self.check(w, bits)
            self.assertLess(coded.rel_error, 1.2 * 2.0 ** -bits, f"bits={bits} {coded.rel_error}")

    def test_rectangular_and_identity_row_side(self):
        rng = np.random.default_rng(11)
        w = (rng.normal(0, 1, size=(48, 96)) * np.linspace(0.3, 3.0, 48)[:, None]).astype(np.float32)
        coded = self.check(w, 4, rows_block=0, cols_block=32)
        self.assertEqual(coded.record["rows"], "none")
        self.assertEqual(coded.record["cols"], "rht32")
        # with no row mixing the row scale carries the row norms, so a 10x norm spread stays accurate
        self.assertLess(coded.rel_error, 0.12)
        self.assertGreater(coded.row_scale.max() / coded.row_scale.min(), 5.0)

    def test_row_hadamard_keeps_row_scale_flat(self):
        rng = np.random.default_rng(12)
        w = rng.normal(0, 0.1, size=(128, 128)).astype(np.float32)
        coded = self.check(w, 3)
        self.assertEqual(coded.rows_block, 128)
        np.testing.assert_array_equal(coded.row_scale, np.ones(128, dtype=np.float32))
        np.testing.assert_array_equal(np.abs(coded.su), np.ones(128, dtype=np.float32))
        np.testing.assert_array_equal(np.abs(coded.sv), np.ones(128, dtype=np.float32))

    def test_block_scale_targets_the_grid_std(self):
        rng = np.random.default_rng(13)
        w = rng.normal(0, 0.02, size=(64, 64)).astype(np.float32)
        coded = E.quantize_matrix(w, 3, device="cpu", rows_block=64, cols_block=64, fill=1.0)
        target = E.rotate(w / coded.post[:, None] / coded.su[None, :],
                          coded.rows_block, coded.cols_block)
        grid_target = target / np.repeat(coded.block_scale.astype(np.float32), 16)[None, :]
        std = grid_target.reshape(64, 4, 16).std(axis=(0, 2))
        np.testing.assert_allclose(std, F.GRID_STD, rtol=0.05)
        # fill scales the target: at 0.8 the block's target sits at 80% of the grid's std
        c8 = E.quantize_matrix(w, 3, device="cpu", rows_block=64, cols_block=64, fill=0.8)
        np.testing.assert_allclose(c8.block_scale.astype(np.float32),
                                   coded.block_scale.astype(np.float32) / 0.8, rtol=0.01)
        self.assertLessEqual(c8.clipped, coded.clipped)   # a 64x64 Gaussian usually clips nothing

    def test_sign_streams_are_prefixes(self):
        """A shorter side's signs are the longer side's first entries, as in the published file."""
        long_in = E.signs(4096, "in")
        for n in (16, 512, 1024):
            np.testing.assert_array_equal(E.signs(n, "in"), long_in[:n])
        self.assertEqual(set(np.unique(long_in)), {-1.0, 1.0})
        # the two sides are different streams
        self.assertLess(abs(float((long_in == E.signs(4096, "out")).mean()) - 0.5), 0.05)
        # and the seed changes them
        self.assertLess(float((E.signs(4096, "in", seed=1) == long_in).mean()), 0.6)

    def test_blocks_match_the_published_file(self):
        """Every dimension of the 3.0bpw release, with its descriptor's block."""
        for n, block in [(10240, 2048), (6144, 2048), (12288, 4096), (17408, 1024), (1024, 1024),
                         (15488, 128), (15616, 256), (48, 0)]:
            self.assertEqual(E.default_block(n), block, n)
            self.assertEqual(E.release_block(n), block, n)
        self.assertEqual(E.default_block(5120), 1024)      # what the rule gives
        self.assertEqual(E.release_block(5120), 128)       # what the release uses
        self.assertEqual(E.default_block(64, cap=16, floor=16), 16)


@cuda_only
class TestCudaKernel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from nariq import cuda as C
        cls.C = C
        C.extension()

    def test_kernel_codebook_is_exact(self):
        np.testing.assert_array_equal(self.C.kernel_codebook(), F.codebook())

    def test_kernel_matches_the_reference_distortion(self):
        import torch
        for bits in range(1, 7):
            tgt = gaussian_tiles(256, 20 + bits)
            wk, vk = self.C.quantize_tiles(tgt, bits)
            wr, vr = V.quantize_tiles(tgt, bits, device="cuda", dtype=torch.float16)
            self.assertTrue(F.is_tail_biting(wk, bits), bits)
            rel_k = np.linalg.norm(vk - tgt) / np.linalg.norm(tgt)
            rel_r = np.linalg.norm(vr - tgt) / np.linalg.norm(tgt)
            # fp16 ties and accumulation order differ, so a few windows differ; the distortion must not
            self.assertLess(abs(rel_k - rel_r) / rel_r, 0.01, f"bits={bits} {rel_k} vs {rel_r}")
            self.assertGreater((wk == wr).mean(), 0.9, f"bits={bits}")

    def test_matrix_through_the_kernel(self):
        o = Oracle()
        rng = np.random.default_rng(21)
        w = rng.normal(0, 0.02, size=(256, 256)).astype(np.float32)
        for bits in (2, 4):
            coded = E.quantize_matrix(w, bits, device="cuda", kernel=True)
            want = o.dequantize(coded.bytes_(), coded.k, coded.n, coded.bits, coded.block_scale,
                                coded.su, coded.post, coded.descriptor())
            np.testing.assert_array_equal(E.reconstruct(coded), want)
            self.assertLess(coded.rel_error, 1.2 * 2.0 ** -bits)


if __name__ == "__main__":
    unittest.main(verbosity=2)
