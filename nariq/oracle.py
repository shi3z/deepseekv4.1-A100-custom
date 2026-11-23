"""ctypes access to nari-llama.cpp's own trellis helpers, as the ground truth for `nariq.format`.

`libggml-base.so` from the fork exports the host decode path (`ggml_trellis_decode_rows`,
`ggml_trellis_dequantize`) and the side transforms, which is exactly what `nariq/decode_reference.py`
in the fork uses to build a dense reference from a GGUF.  Tests compare our NumPy implementation
against these, so the encoder is checked against the decoder that will actually read its output.

Set NARIQ_GGML to the library; the default is the CPU build under /mnt/ssd/git/nari-llama.cpp.
"""

from __future__ import annotations

import ctypes
import os

import numpy as np

DEFAULT = "/mnt/ssd/git/nari-llama.cpp/build-cpu/bin/libggml-base.so"
GGML_TYPE_TRL1 = 44


def library_path() -> str:
    return os.environ.get("NARIQ_GGML", DEFAULT)


class Oracle:
    """The fork's host trellis helpers.  Arrays are passed by pointer; nothing here copies silently."""

    def __init__(self, path: str | None = None):
        self.path = path or library_path()
        if not os.path.exists(self.path):
            raise FileNotFoundError(
                f"{self.path}: build the fork first, e.g. "
                "cmake -S . -B build-cpu -DGGML_CUDA=OFF -DGGML_METAL=OFF && cmake --build build-cpu -j")
        self.lib = ctypes.CDLL(self.path)
        p, i64, i32 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int
        self.lib.ggml_trellis_decode_rows.argtypes = [i32, p, i64, i64, i64, p, p]
        self.lib.ggml_trellis_decode_rows.restype = None
        self.lib.ggml_trellis_dequantize.argtypes = [i32, p, i64, i64, p, p, p, p, p, p, i32, p]
        self.lib.ggml_trellis_dequantize.restype = ctypes.c_bool
        self.lib.ggml_trellis_desc_supported.argtypes = [i64, i64, p, i32]
        self.lib.ggml_trellis_desc_supported.restype = ctypes.c_bool
        self.lib.ggml_trellis_rht.argtypes = [p, i64, i32]
        self.lib.ggml_trellis_rht.restype = None
        self.lib.ggml_trellis_hadfull_m.argtypes = [i64]
        self.lib.ggml_trellis_hadfull_m.restype = i32
        self.lib.ggml_trellis_hadfull_slice.argtypes = [p, i64, p, i32, i32, i32, ctypes.c_bool, p, p, p]
        self.lib.ggml_trellis_hadfull_slice.restype = ctypes.c_bool

    @staticmethod
    def _ptr(a):
        return None if a is None else np.ascontiguousarray(a).ctypes.data

    def decode_rows(self, data: np.ndarray, k: int, n: int, bits: int,
                    s16: np.ndarray | None = None, n0: int = 0, n_rows: int | None = None) -> np.ndarray:
        rows = n if n_rows is None else n_rows
        out = np.zeros((rows, k), dtype=np.float32)
        s = None if s16 is None else np.ascontiguousarray(s16, dtype=np.float16)
        self.lib.ggml_trellis_decode_rows(GGML_TYPE_TRL1 + bits - 1, self._ptr(data), k, n0, rows,
                                          self._ptr(s), out.ctypes.data)
        return out

    def dequantize(self, data: np.ndarray, k: int, n: int, bits: int, s16, pre, post, desc,
                   pin=None, pout=None) -> np.ndarray:
        out = np.zeros((n, k), dtype=np.float32)
        d = np.ascontiguousarray(desc, dtype=np.int32)
        args = [self._ptr(np.ascontiguousarray(s16, dtype=np.float16)),
                self._ptr(np.ascontiguousarray(pre, dtype=np.float32)),
                self._ptr(np.ascontiguousarray(post, dtype=np.float32)),
                self._ptr(None if pin is None else np.ascontiguousarray(pin, dtype=np.int32)),
                self._ptr(None if pout is None else np.ascontiguousarray(pout, dtype=np.int32))]
        ok = self.lib.ggml_trellis_dequantize(GGML_TYPE_TRL1 + bits - 1, self._ptr(data), k, n,
                                              *args, d.ctypes.data, d.size, out.ctypes.data)
        if not ok:
            raise ValueError("ggml_trellis_dequantize rejected the descriptor or the gathers")
        return out

    def desc_supported(self, k: int, n: int, desc) -> bool:
        d = np.ascontiguousarray(desc, dtype=np.int32)
        return bool(self.lib.ggml_trellis_desc_supported(k, n, d.ctypes.data, d.size))

    def rht(self, v: np.ndarray, block: int) -> np.ndarray:
        out = np.ascontiguousarray(v, dtype=np.float32).copy()
        self.lib.ggml_trellis_rht(out.ctypes.data, out.size, block)
        return out

    def hadfull_m(self, length: int) -> int:
        return int(self.lib.ggml_trellis_hadfull_m(length))

    def hadfull(self, v: np.ndarray, inverse: bool) -> np.ndarray:
        out = np.ascontiguousarray(v, dtype=np.float32).copy()
        tmp = np.zeros(2 * out.size, dtype=np.float32)
        ok = self.lib.ggml_trellis_hadfull_slice(out.ctypes.data, out.size, None, 0, 1, 0, inverse,
                                                 None, None, tmp.ctypes.data)
        if not ok:
            raise ValueError(f"ggml_trellis_hadfull_slice rejected a length of {out.size}")
        return out
