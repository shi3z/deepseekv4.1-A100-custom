# NariQ-compatible quantization encoder

A BF16 -> `native_trellis` checkpoint -> NariQ GGUF pipeline for `nari-labs/nari-llama.cpp`.  The format and
the measured behaviour of the reference encoder are written up in [FINDINGS.md](FINDINGS.md).

Layout:

| file | what it is |
| --- | --- |
| `format.py` | the NariQ v1 coded-tensor format in NumPy: codebook, tile ring, packing, side transforms, dequantize |
| `oracle.py` | ctypes access to the fork's own `ggml_trellis_*` host helpers, used as the ground truth |
| `tools/gguf_head.py` | dump a GGUF's KV metadata and tensor directory from a prefix of the file |
| `tests/` | one test module per phase; every format claim is checked against the fork's decoder |

Build the oracle once:

```sh
cd /mnt/ssd/git/nari-llama.cpp
cmake -S . -B build-cpu -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF -DGGML_METAL=OFF
cmake --build build-cpu -j 32         # libggml-base.so is enough for the tests
```

Run the tests (`NARIQ_GGML` overrides the library path):

```sh
python -m unittest discover -s nariq/tests -v
```
