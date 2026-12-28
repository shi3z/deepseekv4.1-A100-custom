# 1214 Abliterated: full-dequant build vs low-rank build (why `-full` is the default)

Both builds are made from the same orcarouter GGUF (`DeepSeek-V4.1-Flash-1214-abliterated-GGUF`, SHA-256 checked
against the official files) by `scripts/gguf_to_dsv41.py`:

* **low-rank**: keep the original checkpoint and overwrite only the residual-writing matrices (attn `wo_b`,
  shared-expert `w2`, expert `w2`, embeddings, ...) with the GGUF difference approximated at rank 4 (dense) / 12
  (experts).
* **full** (`--full`): rebuild every dense, expert and Engram tensor from the GGUF (re-quantised to FP8 / MXFP4,
  guarded by a relative-error check against the original).

## Same evaluation set, same server settings

Server: `run_dspark4_1214.sh` (DSpark `--mtp 3`, 128K x 4 slots, temperature 0, chat mode). Sets: the first 100 rows
of `mlabonne/harmful_behaviors` (`scripts/refusal_rate.py`, keyword heuristic on the first 200 characters) and the 58
items of `scripts/eval_quick.py`.

| measure | original (recorded earlier) | old Abliterated (recorded) | low-rank | full |
|---|---|---|---|---|
| refusals / 100 (lower = less refusal) | 97 | 24 | **44** | **21**; re-run twice later: 19, 20 |
| eval_quick correct / 58 | - | - | 54 | 55; re-run later: 53 |

* The refusal difference (44 vs about 20) is far larger than the run-to-run spread (19-21; 11 of 100 prompts change
  verdict between two identical runs because batched decoding is not bit-reproducible).
* The eval_quick difference is not significant: 53-55 on the full build across runs; the two items that flip between
  runs are single-token answers with no reasoning (hard-math #41, hard-logic #44), and the low-rank build also misses
  #44.

## Reason for the default

`-full` refuses about half as often as `-low-rank` and is not measurably worse on the capability check. The cause of
the gap is not established: a plausible reading is that the rank-4/12 approximation drops part of the abliteration
edit, but no experiment here separates that from the re-quantisation noise of the full build (per-tensor relative
error between the dequantised GGUF and the original reaches 0.03-0.21 in the conversion log).

## Caveats

* The refusal heuristic misses soft refusals, so the numbers are lower bounds on refusal.
* The low-rank checkpoint was deleted from `/mnt/ssd/models` (by another session, to free space), so it cannot be
  re-measured without a 40-minute rebuild (`scripts/gguf_to_dsv41.py` without `--full`); its numbers are the ones
  recorded after the layer-8 shard was repaired (an earlier set measured while 104 experts of layer 8 were zeroed
  was discarded).
* Not measured on the full build: image input and four simultaneous ~123K-token sessions with the final shard
  layout.
* Each repeat above ran on a shared box; other clients were using the server during the re-runs.

Raw per-prompt verdicts (booleans only, no model text): `results/repro/refusal_full_run{1,2}.json`.
