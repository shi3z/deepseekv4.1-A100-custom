"""The CUDA Viterbi quantizer: JIT build of `ext/nariq_quant.cu` and a NumPy-level wrapper.

`quantize_tiles` has the same contract as `nariq.viterbi.quantize_tiles` (the PyTorch reference), so the
two can be compared tile for tile.  The kernel is exllamav3's with NariQ's codebook; see the .cu file.

Environment: NARIQ_BUILD_DIR (default /mnt/ssd/nariq-build) for the extension build tree, CUDA_HOME for
the toolkit, TORCH_CUDA_ARCH_LIST to narrow the architectures (default 8.0, this box's A100s).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from . import format as F

_EXT = None
HERE = Path(__file__).resolve().parent


def extension():
    """Build (once) and return the compiled extension module."""
    global _EXT
    if _EXT is not None:
        return _EXT
    import torch
    from torch.utils.cpp_extension import load

    build = Path(os.environ.get("NARIQ_BUILD_DIR", "/mnt/ssd/nariq-build"))
    build.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.0")
    # torch resolves CUDA_HOME when cpp_extension is imported, and the PATH nvcc here is 11.8 while
    # torch is built against 12.4; nvcc also needs a TMPDIR it can write to.
    import torch.utils.cpp_extension as cpp_ext
    cuda = os.environ.get("CUDA_HOME") or f"/usr/local/cuda-{torch.version.cuda}"
    if os.path.isdir(cuda):
        os.environ["CUDA_HOME"] = cuda
        cpp_ext.CUDA_HOME = cuda
    os.environ.setdefault("TMPDIR", str(build / "tmp"))
    Path(os.environ["TMPDIR"]).mkdir(parents=True, exist_ok=True)
    _EXT = load(name="nariq_quant", sources=[str(HERE / "ext" / "nariq_quant.cu")],
                extra_cuda_cflags=["-O3", "--use_fast_math", "-lineinfo"],
                build_directory=str(build), verbose=False)
    return _EXT


def kernel_codebook(device="cuda") -> np.ndarray:
    """The grid the kernel computes, as integers: must equal `nariq.format.codebook()`."""
    import torch
    out = torch.empty(65536, dtype=torch.float32, device=device)
    extension().codebook(out)
    v = out.cpu().numpy() * 128.0
    return np.rint(v).astype(np.int16)


QUEUED_WAVES = 4      # must match the .cu launcher: resident waves queued per launch


def quantize_tiles(target: np.ndarray, bits: int, device="cuda",
                   scratch_bytes: int = 6 << 30) -> tuple[np.ndarray, np.ndarray]:
    """Quantize (T, 256) ring-order targets in grid units.  Returns (windows uint16, values int16)."""
    import torch

    bits = F.check_bits(bits)
    ext = extension()
    tgt = np.ascontiguousarray(target, dtype=np.float32)
    if tgt.ndim != 2 or tgt.shape[1] != F.RING:
        raise ValueError(f"targets must be (T, {F.RING}), got {tgt.shape}")
    dev = torch.device(device)
    resident, _shmem, hist_per_tile, cost_per_tile = ext.scratch(dev.index or 0, bits)
    # one wave of tiles, or as many as the scratch budget allows
    per_tile = 2 * hist_per_tile + 2 * cost_per_tile
    batch = int(max(1, min(resident * QUEUED_WAVES, scratch_bytes // max(per_tile, 1))))
    temp_edges = torch.empty(batch * hist_per_tile, dtype=torch.int16, device=dev)
    temp_costs = torch.empty(max(batch * cost_per_tile, 1), dtype=torch.float16, device=dev)

    windows = np.empty((tgt.shape[0], F.RING), dtype=np.uint16)
    for start in range(0, tgt.shape[0], batch):
        chunk = torch.from_numpy(tgt[start:start + batch] / 128.0).to(dev)
        out_tiles = torch.empty_like(chunk)
        out_idx = torch.empty(chunk.shape, dtype=torch.int16, device=dev)
        ext.quantize_tiles(chunk, out_tiles, out_idx, temp_costs, temp_edges, bits)
        windows[start:start + batch] = out_idx.cpu().numpy().view(np.uint16)
    return windows, F.codebook()[windows.astype(np.int64)]
