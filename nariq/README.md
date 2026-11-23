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

## The pipeline

```sh
# 1. BF16 checkpoint -> native_trellis export (GPU; ~1 hour for 27B at 3 bits on one A100)
CUDA_VISIBLE_DEVICES=4 python -m nariq.export /mnt/ssd/models/Qwen3.8-27B OUT --bits 3 --embed-bits 2

# 2. export -> NariQ GGUF (the fork's own converter dispatches on quant_method = native_trellis)
python /mnt/ssd/git/nari-llama.cpp/convert_hf_to_gguf.py OUT --outfile model.gguf --outtype bf16 --no-mtp

# 3. check the file against the encoder that made it, through the fork's own decoder
python /mnt/ssd/git/nari-llama.cpp/nariq/decode_reference.py model.gguf dense.gguf \
    --library /mnt/ssd/git/nari-llama.cpp/build-cpu/bin/libggml-base.so --outtype bf16
python -m nariq.tools.roundtrip_check OUT model.gguf dense.gguf
```

`nariq/tools/make_tiny_model.py` builds an 8-layer Qwen3.5 with the same shape relations (the linear
attention's head split, the gated attention's doubled q projection, the partial rope sections) so the
whole pipeline can be exercised in a couple of minutes.

| file | what it is |
| --- | --- |
| `viterbi.py` | the tail-biting Viterbi in PyTorch: the readable reference |
| `ext/nariq_quant.cu`, `cuda.py` | exllamav3's Viterbi kernel with NariQ's codebook (~35k tiles/s on an A100) |
| `encode.py` | one matrix -> the native export's tensors, with the scale policy |
| `fast.py` | the GPU twins of the rotation, tiling, packing and reconstruction |
| `export.py` | a whole checkpoint -> a `native_trellis` directory |
| `tools/roundtrip_check.py` | every coded tensor of a GGUF against our own reconstruction, in bf16 |
