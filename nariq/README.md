# NariQ-compatible quantization encoder

A BF16 -> `native_trellis` checkpoint -> NariQ GGUF pipeline for
[nari-labs/nari-llama.cpp](https://github.com/nari-labs/nari-llama.cpp), with the tail-biting Viterbi
quantizer taken from [turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3) and
rescored for NariQ's own codebook.  Both upstreams are MIT.

What the format is, and what the published reference encoder measurably does and does not do, is in
[FINDINGS.md](FINDINGS.md).

## What is checked, and against what

Every format claim is checked against **the decoder that will read the output**: `nariq/oracle.py`
calls `ggml_trellis_decode_rows`, `ggml_trellis_dequantize`, `ggml_trellis_rht` and
`ggml_trellis_hadfull_slice` from the fork's own `libggml-base.so` through ctypes, which is what the
fork's `nariq/decode_reference.py` does too.  The CUDA kernel's 65,536-entry grid is compared with that
decoder's, entry for entry.  A whole GGUF is checked by decoding it and comparing with the encoder's
own reconstruction, module by module, including the ones the converter rewrites with V-head gathers.

```sh
python -m unittest discover -s nariq/tests -v                      # 40 tests, no GPU needed
CUDA_VISIBLE_DEVICES=4 NARIQ_TEST_CUDA=1 python -m unittest discover -s nariq/tests
```

## The pipeline

```sh
# 0. the oracle: a CPU build of the fork (libggml-base.so is enough for the tests)
cmake -S /mnt/ssd/git/nari-llama.cpp -B build-cpu -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF
cmake --build build-cpu -j 32

# 1. optional: what the model's activations actually are, for the weighting and the allocation
llama-imatrix -m bf16.gguf -f wiki.train.raw -o imatrix.gguf -c 2048 --chunks 64 -ngl 40

# 2. BF16 checkpoint -> native_trellis export (~50 minutes for 27B at 3 bits on one A100)
CUDA_VISIBLE_DEVICES=4 python -m nariq.export /mnt/ssd/models/Qwen3.8-27B OUT \
    --bits 3 --embed-bits 2 --head-bits 3 --imatrix imatrix.gguf --refit post

# 3. a per-module bit allocation for a target bitrate, from one uniform run
python -m nariq.tools.bit_plan /mnt/ssd/models/Qwen3.8-27B --imatrix imatrix.gguf \
    --errors OUT/nariq-export.json --target-bpw 3.0 --out plan.json          # then --plan plan.json

# 4. export -> GGUF -> checked, perplexity, KL
python -m nariq.tools.evaluate OUT model.gguf --reference bf16.gguf --skip-dense
python -m nariq.tools.roundtrip_check OUT model.gguf --oracle --skip-embed --modules 8
```

`nariq/tools/make_tiny_model.py` builds an 8-layer Qwen3.5 with the same shape relations (the linear
attention's head split, the gated attention's doubled q projection, the partial rope sections), so the
whole pipeline -- export, convert, load, generate -- runs in a couple of minutes.

## Files

| file | what it is |
| --- | --- |
| `format.py` | the NariQ v1 coded-tensor format in NumPy: codebook, tile ring, packing, side transforms, dequantize |
| `oracle.py` | ctypes access to the fork's own `ggml_trellis_*` helpers: the ground truth |
| `viterbi.py` | the tail-biting Viterbi in PyTorch, the readable reference |
| `ext/nariq_quant.cu`, `cuda.py` | exllamav3's Viterbi kernel with NariQ's codebook, ~35k tiles/s on an A100 |
| `encode.py` | one matrix -> the native export's tensors, with the scale policy |
| `fast.py` | the GPU twins of the rotation, tiling, packing and reconstruction |
| `imatrix.py` | activation statistics -> the per-input-channel weighting the format's `pre` slot is for |
| `export.py` | a whole checkpoint -> a `native_trellis` directory (the only model-aware file) |
| `tools/` | `measure`, `evaluate`, `roundtrip_check`, `bit_plan`, `gguf_head`, `make_tiny_model` |

Only `export.py` knows anything about a model: the list of Qwen3.5 linears to code.  Everything below
it takes `(W, bits, row transform, column transform)`, which is what a DeepSeek MoE expert is too.

## Measured

Qwen3.8-27B, 26.889 G parameters, wikitext-2 (ctx 2048, 32 chunks) through the fork's own
`llama-perplexity`; KL is the fork's `test-trellis-model` + `compare_logits.py`, 65 logit rows.

| model | bits/weight | PPL | mean KL vs BF16 | top-1 |
| --- | ---: | --- | ---: | ---: |
| BF16 | 16 | 6.1963 +- 0.0831 | - | - |
| published NariQ 3.0bpw | 3.012 | 6.3523 +- 0.0835 | 0.1089 | 86.2% |
| ours, uniform 3-bit, BF16 head | 3.585 | 6.3686 +- 0.0861 | 0.0681 | 90.8% |

**This is bitstream compatibility plus a measured starting point, not a reproduction of NariQ's
quality.**  A uniform bitrate at 3.59 bits per weight does not beat the reference's mixed 2-6 bit
allocation at 3.01, and no claim here rests on the files being readable by the same runtime.
