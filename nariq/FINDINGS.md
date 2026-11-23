# NariQ v1: what the format is, and what the reference encoder does

Sources: `nari-labs/nari-llama.cpp` at 8e0e016 (clone: /mnt/ssd/git/nari-llama.cpp) and
`turboderp-org/exllamav3` at 8c593e4 (clone: /mnt/ssd/git/exllamav3).  The reference artefacts are the
published `nari-labs/Qwen3.8-27B-NariQ-GGUF` files; byte ranges of the 3.0bpw file are cached under
/mnt/ssd/nariq-ref (header, `blk.0.ffn_gate`, `blk.0.ssm_alpha`).

## 1. The format did not need reverse engineering from the kernels

`nariq/FORMAT.md` in the fork documents version 1, and `ggml/src/ggml-trellis.cpp` is a plain-C++ host
decoder for it — the same one `nariq/decode_reference.py` calls through ctypes.  So the encoder is checked
against the decoder that will actually read its output (`nariq/oracle.py`), not against a second guess.

The bitstream, tile ring and packing are **EXL3's**, bit for bit: a 16x16 tile is a ring of 256 positions,
position p's 16-bit state is ring bits [(p+1)k - 16, (p+1)k) read MSB first and wrapped (tail-biting), the
ring is stored as `8k` uint32 words with ring bit 0 at the MSB of word 0, and the ring-position -> element
map is exllamav3's tensor-core fragment order.  NariQ's element map is EXL3's **transposed**: a NariQ tile
element is (output row, input column), an EXL3 one is (input row, output column).  Codes are stored
output-tile-major: tile (i, J) at word offset `(J * K/16 + i) * 8k`.

## 2. The codebook is NOT EXL3's mul1

Both multiply the state by `0x83DCD12D`.  EXL3's mul1 then sums the four whole bytes of the product and maps
`1024 + bytesum` through fp16 (`k_inv = 0x1eee`, `k_bias = 0xc931`) to a unit-variance value.  NariQ instead
sums the four bytes' **top 6 bits** and subtracts 126:

```c
uint32_t x = state * 0x83DCD12Du;
int v = ((x >> 2) & 63) + ((x >> 10) & 63) + ((x >> 18) & 63) + ((x >> 26) & 63) - 126;   // [-126, 126]
```

so the grid is integral (its INT8 CUDA path multiplies it directly) with std
`sqrt(4 * (2^12 - 1) / 12) = 36.9459`.  Correlation with mul1 is 0.998 — the same sum, coarsened — but the
maps differ by up to 0.1 unit-variance units, so a Viterbi scored with mul1 would not be scored with NariQ's
codebook.  `nariq.format.codebook()` is verified against `ggml_trellis_decode_rows` for all of TRL1..TRL6.

## 3. Side transforms and scales

`W = P_out diag(post) T_rows^T W_hat T_cols diag(pre) P_in`, `W_hat = grid * s16`, with `s16` one f16 scale
per 16 **input** columns (shared by every output row), `pre` one f32 per input column, `post = sv * row_scale`
one f32 per output row.  Descriptor kinds: 0 identity, 1 normalised block Sylvester Hadamard, 2 whole-slice
Hadamard (Paley factors 12/20/68 for the non-power-of-two part).

The published 3.0bpw file uses **only kinds 0 and 1**, one part, one shard — no whole-slice Hadamard, no fused
parts.  Blocks: the hidden dimension 5120 always gets 128, while 10240 and 6144 get 2048, 17408 gets 1024,
the lm_head bands' 15488 gets 128 and 15616 gets 256.  `pin`/`pout` appear only where llama.cpp's linear
attention wants a different V-head order (64 `trellis_pin`, 240 `trellis_pout`); the converter builds those
itself, so an encoder that writes HF order never needs them.

Per-module bitrates in the 3.0bpw release are mixed TRL2..TRL5 (plus TRL6 for the first lm_head band):
`ssm_alpha`/`ssm_beta` are always 5-bit, `attn_v`/`attn_k` mostly 5-bit, the FFN mostly 2-3 bit.  The lm_head
is 16 frequency bands, 6/4/3/2,2,2... bits, with `output.vocab_gather`; `token_embd` is a single TRL2 matrix.

## 4. What the reference encoder's scales actually look like

Measured on `blk.0.ffn_gate` (TRL2, K=5120, N=17408, desc `[1,1024,1,1,128,1,1,17408]`), decoded bit-exactly
and compared with the original BF16 `model.language_model.layers.0.mlp.gate_proj.weight`:

| quantity | value |
| --- | --- |
| reference reconstruction error, Frobenius | **0.3673** relative |
| grid vs. its own rotated target | 0.3552 relative, correlation 0.938 |
| `pre` | random signs, \|pre\| in [0.979, 1.025], uncorrelated with column norms (r = 0.007) |
| `post` | random signs, \|post\| in [0.976, 1.026], uncorrelated with row norms (r = 0.006) |
| `s16` | 2.79e-4 .. 5.51e-4, rising monotonically with the input block index |
| rotated per-block rms | flat: 100.1e-4 .. 102.4e-4 (±1%) |

So the magnitude lives entirely in `s16`; `pre` and `post` are sign vectors with a ±2.5% modulation that
tracks neither row nor column norms.  Because `s16` rises ~45% while the data's rms is flat, the target grid's
std falls from 35.8 (block 0) to 24.8 (block 319) and the **per-block relative error degrades monotonically
from 0.278 to 0.580**.  A scale that held every block at the codebook's std would put every block near 0.278,
i.e. about 1.28x lower Frobenius error overall.

That is *not* evidence the reference is wrong: a coarser scale where a channel matters less is what an
importance- (Hessian-) weighted allocation looks like, and after the 128-wide column Hadamard such a weight is
constant inside each 128-block, which is what `s16` shows (within-group cv 1%).  Frobenius error cannot tell
the two apart, which is exactly why bitstream compatibility must never be reported as paper-equivalent
quality.

## 5. Consequences for the encoder

* The EXL3 tail-biting Viterbi can be reused unchanged in structure; only the codebook scoring changes.  Its
  state convention: cost arrays are indexed by the low `16-k` bits of the window, candidate k new bits go in
  the top, and the predecessor is `state >> k`.
* `quantize_tiles_use_optimized` is false for sm_80, so an A100 runs the generic kernel — the one that costs
  `2 * (65536 >> k)` halves of shared memory and `L * (65536 >> k)` uint16 of global history per tile.
* Nothing in the encoder needs the model architecture: a coded module is (W, bits, row/col transform blocks).
