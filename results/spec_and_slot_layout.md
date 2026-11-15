# What actually limits decode on this server: the slot layout, not drafting

Date: 2026-11-15. One request at a time, 4xA100 80GB PCIe, `devices 2,3,0,1`, EP shards 92,100,97,95,
the abliterated checkpoint, greedy, 200 output tokens. Every figure below is the server's own
`tok/s decode` (prefill excluded), from `results/spec_probe*.log`.

## 1. The finding

| configuration | `max_seqs` | `max_batch` | decode |
|---|---:|---:|---:|
| `DSV41_SLOT_CAPS` unset, `--max-seq-len 32768` | 1 | 1 | **58 tok/s** |
| `DSV41_SLOT_CAPS` unset, `--max-seq-len 1048576` | 1 | 1 | **54-55 tok/s** |
| `DSV41_SLOT_CAPS="64k,64k,64k,64k"`, `--max-seq-len 131072` | 4 | 3 | **58.9 tok/s** |
| **production: `DSV41_SLOT_CAPS="1m,64k,64k,64k,512k"`, `--max-seq-len 1048576`** | **20** | 4 | **10-11 tok/s** |

The context length is almost free: 1M against 32K costs 6%. What costs 5.4x is the **number of flat
cache rows the layout reserves** -- 20 with the 1M and 512K slots, 4 without them. A 1M-capable profile
therefore makes every request on the server, however short, decode five times slower.

Clients compact at 48K (`~/bin/dsv41-litellm.yaml` advertises 48K/16K on the agent entries), so the 1M
slot is being paid for on every token and used by nothing. Dropping it is a one-line change to
`run_1m_6slots.sh` worth about 5x on decode, at the cost of the 1M prompt capability.

## 2. Drafting (DSpark, `--mtp`) measured for the first time on this hardware

The batched server never reaches the speculative path: `generate_stream` only falls back to `generate`
(which dispatches to `_generate_mtp_locked`) when `max_seqs <= 1`. So this was measured with
`--max-seqs 1`, which also makes `max_batch = 1 + mtp = 5` instead of the slot layout's
`max_decode_slots * (1 + mtp) = 20` -- the shape that OOM'd on 2026-11-13. No extra VRAM.

Same configuration, `--mtp 4` (`verify_rows=5`) against `--mtp 0`:

| task | no drafting | drafting | ratio | accepted/step |
|---|---:|---:|---:|---:|
| count from 100 | 57.9 | 19.0 | **0.33x** | ~0 |
| HTML+JS page | 58.9 | 91.2 | **1.55x** | |
| English prose | 57.9 | 50.9 | 0.88x | |
| Japanese prose | 58.4 | 56.4 | 0.97x | 1.29 |
| CSV to JSON | 58.3 | 71.3 | **1.22x** | 4.00 |

A 5-row verify step costs about 3x a 1-row step, so drafting needs more than 3 tokens a step to win.
Only the JSON task reached that (4.0 accepted, 5.0 tokens a step). **Rows are not free; they cost
roughly linearly.** The earlier reading -- that per-slot throughput barely falls with concurrency, so
rows must be cheap -- was the wrong inference: per-slot throughput holds up because the batched graph
already pays for all `max_batch` rows, and that payment is itself most of why production is slow.

So drafting is not the next thing to build. The slot layout is the next thing to change, and it is
worth more (5.4x against 1.0-1.5x) for one line instead of several hundred in the decode hot path.

## 3. What it would take to draft in the batched server, if it is ever worth it

`DSparkRows` is already written for S sequences (`draft_kv[S, block, head_dim]`, per-row `seq` in
`write_main_rows`, `draft_rows` returning `[S, block]`, `capture(S)`), and `rt.step` already takes a
per-row `seq` and `pmax`, so the batch shape is expressible. There is no KV rollback to write: the
single-sequence path keeps the logical position `p_last` and the physical `written_max` apart and lets
`pmax` mask the rejected tail, which the next step overwrites. What is missing is the batched worker
integration: per-slot `main_h` / `written_max`, the accept loop, emitting several tokens a step through
the existing penalty / EOS / stop / repetition-loop bookkeeping, and seeding DSpark per slot after
prefill -- `_write_prefix_draft_hidden` writes seq 0 only, and DSpark has no `copy_seq` to move a
slot-0 prefill into the target slot's ring.
