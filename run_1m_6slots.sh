#!/usr/bin/env bash
# run_1m_6slots.sh: 1M context on 4x A100, with per-slot capacities so the big slot costs nothing for short sessions
# Context: 1,048,576 (1M tokens), slot capacities "1m,64k,64k,64k,512k" (DSV41_SLOT_CAPS):
#   slot 0 = the prefill scratchpad, which must be the largest, so it bounds the longest prompt (1M)
#   slot 4 = 512K, slots 1-3 = 64K each; the largest decode slot is listed LAST on purpose: the flat cache buffer
#   holds (first unit of the last slot + the largest slot's units), so putting 512K first would waste 35 % of it
#   instead of 22 % (measured with dsv41/slots.py: 13.44 GiB against 11.25).
# Compressed cache: 11.25 GiB over the four GPUs, 2.81 per GPU -- LESS than the 512K x 5 profile's 12.50 / 3.13,
# because the capacity sum (1,792K token-rows) is smaller than 5 x 512K (2,560K).  Tables under a slot layout are
# allocated once at full size and never grow, so the old+new growth peak that wedged the server on 2026-11-04
# cannot happen here at all.
# Timing to expect: a 1M cold prefill is ~35-40 min with the CED tail (256K measured at 451 s), and decode at 1M
# runs at 5-6 tok/s because every token reads the whole compressed cache (421K measured at 12.5 tok/s).  Long
# sessions are only practical through the prefix cache, which restored 419K in 12.8 s.
#
# WHAT THIS PROFILE COSTS IN CONCURRENCY (measured 2026-11-09, 4 days 20 h into this run).  The 1M scratchpad is
# 16 of the 20 cache rows, so of the four decode slots exactly ONE is above the 64K unit (row 19, 512K; rows
# 16-18 are 64K).  Two agent sessions were live, at 218,384 and 409,470 prompt tokens, and both can only run in
# that one slot:
#   the session holding it        gpu_slot_hit_lcp_409150, suffix 334, prefill 2.5 s
#   the session that lost it      gpu_slot_hit_lcp_65482 -- a stale 65K prefix left in a 64K slot from when its
#                                 context was still small -- so 152,912 tokens recomputed, 717 s EVERY TURN
# End to end that is 1,700-2,400 s per request against 12 s of actual decode, and a client with the default
# 600 s timeout (Claude Code's API_TIMEOUT_MS) never sees an answer.  The blocking is head-of-line, not
# proportional to the request: a 14-token prompt sent during that contention took 503.9 s to return one
# token.  litellm's own timeout is 3600 s with
# num_retries 0, so nothing retries; raise API_TIMEOUT_MS on the client to match, and keep one 200K+ session at a
# time, until the three defects below are fixed (all three need a restart):
#   1. capacity   one decode slot above 64K.  "512k,64k,64k,512k,512k,512k" at --max-seq-len 524288 gives three
#      512K decode slots in 34 cache rows against this profile's 35, i.e. no extra GPU memory, at the cost of 1M.
#      With a 1M scratchpad a second big decode slot does not fit: flat_units = rows[-1] + max(k) and max(k) = 16.
#   2. policy     prefill_policy.decide_policy takes a GPU slot hit whenever the suffix is <= 75 % of the prompt.
#      152,912/218,384 is 70 %, so a 30 % hit wins over the host snapshot, which restored 419K in 12.8 s.
#   3. store      the batched GPU-slot path never writes a host snapshot (only the single-request path at
#      engine.py:4139 does), so a session that is always a GPU-slot hit has no host entry to fall back to: no
#      STORE or EVICT for a base near 216K appears anywhere in the log.
set -eo pipefail

cd /mnt/ssdraid/git/deepseekv4.1

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Prefill & pipeline chunking
export DSV41_MOE_PREFILL_CHUNK=2048
export DSV41_ENGRAM_PREFILL_CHUNK=512
export DSV41_HC_PREFILL_CHUNK=256
export DSV41_SPARSE_ATTN_CHUNK=128
export DSV41_LAYER_COUNTS=10,10,10,10

# 512K Context Horizon
# Both must match max_seq_len at 1M.  EP_CAND_TOKENS sizes the candidate mask the decode indexer writes, so a
# smaller value is not a memory saving but a shape error ("size of tensor a (524304) must match b (1048592)",
# 2026-11-04); the buffer is one bool per token, 5 MiB at 1M.  EP_GRAPH_TOKENS below max_seq_len makes ep.py clone
# the RoPE tables per block instead of sharing the model's (ep.py:599), which costs more than it saves.  What made
# the earlier 1M startups die was neither: it was the decode indexer building [B, 1, H, T] in fp32 plus an fp32
# copy of the key cache, 3,200 MiB per indexer layer at T=1M, now 320 MiB in bf16 (DSV41_INDEX_BF16, decode.py).
export DSV41_EP_GRAPH_TOKENS=1048576
export DSV41_EP_CAND_TOKENS=1048576
# 2026-11-04: allocate the full 512K compressed cache at startup (12.50 GiB over all four GPUs, 3.12 of them on
# GPU 2) instead of growing into it.  Growing needs the old and the new table side by side, so a 499K prompt asked
# for 2.38 GiB on a GPU where another tenant's ASR server had taken 2.27 GiB, failed, and left the partly grown
# tables allocated: every request after that died with "1.31 MiB is free" until a restart.  Reserved up front, the
# transient peak never happens and no co-tenant can take the space first.
export DSV41_CACHE_INIT_TOKENS=131072   # ignored under DSV41_SLOT_CAPS (those tables are allocated at full size)
export DSV41_EP_PREALLOC_TOKENS=32768
export DSV41_EXACT_CACHE_GROW=1

# 4 decode slots of 64K behind a 128K prefill scratchpad.  This replaced "1m,64k,64k,64k,512k" on 2026-11-18
# because that layout cost 5.4x on EVERY decode step, however short the request
# (results/spec_and_slot_layout.md, one request at a time, server-side tok/s with prefill excluded):
#
#   DSV41_SLOT_CAPS unset, --max-seq-len 32768         max_seqs  1    58 tok/s
#   DSV41_SLOT_CAPS unset, --max-seq-len 1048576       max_seqs  1    54-55 tok/s
#   DSV41_SLOT_CAPS="64k,64k,64k,64k"                  max_seqs  4    58.9 tok/s
#   DSV41_SLOT_CAPS="1m,64k,64k,64k,512k"              max_seqs 20    10-11 tok/s
#
# So the context length is nearly free (1M against 32K is 6%) and what costs is max_seqs, the number of flat
# cache rows the layout reserves: 20 with the 1M and 512K slots, 4 without them.  The clients compact at 48K
# (~/bin/dsv41-litellm.yaml advertises 48K/16K on the agent entries), so the 1M slot was paid for on every
# token and used by nothing.
#
# slots.parse_slot_caps requires slot 0 (the scratchpad) to be the largest capacity, so a 128K entry has to be
# listed first as well; slot 0 is what bounds the longest prompt the server can prefill, and it is not a decode
# slot.  "64k x4 + 128k" decode slots therefore spell out as six capacities: unit=64K, k=(2,1,1,1,1,2),
# rows=(0,2,3,4,5,6), max_seqs=7 and flat_units=8, against 20 and 35 before.  Four conversations get 64K each
# for prompt plus output, which is what 48K compaction and 16K of output need, and the fifth gets 128K for a
# long one -- the role the 512K slot used to play, at a fraction of the cost.
# Both DSV41_MAX_SEQS and --max-seqs below are overridden when DSV41_SLOT_CAPS is set: engine.py takes
# max_seqs from the layout (n_units).  They are left as they are so the diff stays the layout alone.
# 2026-11-21, MEASURED AND REVERTED, so nobody spends a restart on it again: "128k,64k,128k" (n_seqs 4,
# 2 decode slots) against this layout (n_seqs 7, 5 decode slots).  results/spec_and_slot_layout.md has decode
# roughly LINEAR in the flat cache rows a layout reserves (20 rows 10-11 tok/s, 4 rows 58.9), and the raw rate
# did behave: the server reported 53.9-55.6 tok/s against 26-30 here.  END TO END IT CHANGED NOTHING -- a
# 200-token request took 46.7 tok/s against 46.8 before -- and with 2 decode slots instead of 5 a second
# request sent at the same time fell to 1.6 tok/s (56.9 s for 93 tokens).  The decode kernel was never the
# limit at this scale; queueing and full prefills are.  Spend the effort on not prefilling (the host cache
# budget and the image-signature fix below), not on fewer rows.
export DSV41_MAX_SEQS=7
export DSV41_SLOT_CAPS="128k,64k,64k,64k,64k,128k"
# consumer-local compressed-cache placement (2026-10-28): each owner's KV/index cache only on the GPUs that read it
# (3.1 GiB/GPU at 512K x 5 rows instead of 7.8 with full mirrors) -- see load.consumer_cache_devices
export DSV41_CACHE_PLACEMENT=local
# long prefills run in segments; between segments the active slots decode (time budget) and one small waiting
# request may be admitted (slot 0 saved/restored around it) -- engine._interleave_step
# 2026-11-21: 1500 -> 4000 ms.  A 117,892-token prefill segments every 8,192 tokens and each segment took
# 13-21 s, so the active slots were decoding 1.5 s out of ~17 (a 9 % duty cycle): a 454-token answer on a 64K
# slot ran its first 320 tokens at ~12 tok/s and its last 134 at 1.52 tok/s (134 tok / 88 s), reported as
# "finished slot=2 tokens=454 in 114.86s (4.0 tok/s)".  4,000 ms puts the duty cycle near 20 %, which costs
# the long prefill about a quarter of its throughput and is the explicit trade in _interleave_step's comment.
export DSV41_PREFILL_SEGMENT_TOKENS=8192
export DSV41_INTERLEAVE_DECODE_MS=4000
export DSV41_INTERLEAVE_ADMIT=1
export DSV41_INTERLEAVE_MAX_NEW_TOKENS=16384

# Communication & Cache Acceleration
export DSV41_EP_COMPACT_XQ=1
export DSV41_GPU_SLOT_CACHE=1
export DSV41_PREFIX_DEDUP_MIRRORS=1
# CED tail on for text, exact for images.  The model code decides per request: `use_ced` requires `images is None`
# and >= DSV41_CED_MIN_TOKENS (2048), so the image cross-talk of 2026-10-04 cannot recur, and that gate was verified
# end to end on 2026-11-04 (a 2,296-token image request read the word in its image and ran at 436 tok/s, the
# exact-path rate from the audit's table; CED would have been 710-795).  Text recall was the open question the audit
# never measured; scripts/longctx_quality.py answers it: 15/15 needles at 32K, 128K and 256K across depths 0.1 to
# 0.9, identical to exact prefill, while the cold prefill falls 42-47 % (128K 357 -> 207 s, 256K 851 -> 451 s).
# Set DSV41_CED=0 to go back to exact prefill for everything.
export DSV41_CED=${DSV41_CED:-1}

# Repetition & Stability Safeguards
export DSV41_REPETITION_PENALTY=1.05
export DSV41_FREQUENCY_PENALTY=0.02
export DSV41_PRESENCE_PENALTY=0.0
export DSV41_PENALTY_WINDOW=2048
export DSV41_PROGRESSIVE_PENALTY=0.0
export DSV41_BAN_CYCLES=1
export DSV41_LOOP_DETECT=1
export DSV41_MIN_LOOP_MATCH=48
export DSV41_MIN_LOOP_CYCLE=1
export DSV41_INTERACTIVE_MAX_NEW=65536
export DSV41_LONG_PROMPT_MAX_NEW=65536

# Prefix Cache (Host RAM & tmpfs)
export DSV41_PREFIX_CACHE_DIR=/dev/shm/dsv41-prefix-cache
# 2026-10-30: 64 entries (16 were all 7 MB entries of 700-token background requests, 0.14 GiB of the 32 GB budget,
# and every 150K+ snapshot had been evicted); prompts under MIN_STORE tokens are not stored; entries of
# PROTECT tokens or more are evicted last (engine._store_prefix_cache_entry, _prefix_tmpfs eviction)
# 2026-11-09: 64 -> 256 entries.  With the client compacting at 48K a base snapshot is ~150 MiB, so 64 entries
# used 10 of the 32 GB budget and the entry count bound first: the 409K session stored a fresh ~1.26 GiB base
# every turn and pushed every other session's base out (EVICT at base=158K..301K), leaving a 218K session with no
# host entry at all.  The GB caps stay as they are, so this cannot grow past 32 GB per tier (host has 1.3 TB free).
# 2026-11-21: 32 -> 128 GB per tier.  The entry bound from 2026-11-09 was right but the BYTE bound then became
# the binding one: the log reported ram=31.98GiB against the 32 GB cap with 101 entries and 1,897 EVICTs, and the
# PROTECT rule cannot help once every entry is long -- engine.py:3077 picks the victim from
# `[e for e in entries if len(e["base_ids"]) < protect] or entries`, so with no short entry left it evicts 200 MiB
# bases by LRU (EVICT base=65,700 size=206.1MiB).  A 118K session's anchor is ~370 MiB and ANCHOR_MAX=2, so its
# own base was gone before its next turn: every turn took policy=full_prefill with
# "MISS new=118,148 best_lcp=117,509" -- 99.5 % of the prompt already known, 639 tokens actually new, 117,892
# recomputed in ~230 s, and the staircase of those MISSes (111,571 / 113,268 / ... / 118,148) shows it repeating
# turn after turn.  At 128 GB the 256-entry bound is the binding one again (256 x ~300 MiB = 75 GiB).  Host has
# 1.26 TB available and /dev/shm 850 GB free, and the two tiers together cannot exceed 256 GB.
export DSV41_PREFIX_CACHE_ENTRIES=256
export DSV41_PREFIX_CACHE_GB=128
export DSV41_PREFIX_TMPFS_ENTRIES=256
export DSV41_PREFIX_TMPFS_GB=128
export DSV41_PREFIX_MIN_STORE_TOKENS=4096
export DSV41_PREFIX_PROTECT_TOKENS=65536
export DSV41_PREFIX_BLOCK_REPLAY=1
export DSV41_PREFIX_BLOCK_SIZE=512
export DSV41_PREFIX_BLOCK_MIN=16
export DSV41_PREFIX_ANCHOR_STRIDE=1024
export DSV41_PREFIX_ANCHOR_MAX=2
# Identical prompts are coalesced into one slot only from this size up.  Below it, a redo is cheaper than
# the wait: a stream of identical 9-token requests ran one at a time with three slots idle (2026-11-13).
export DSV41_DEDUP_MIN_TOKENS=4096
# Expert weight reuse needs tokens per step, and the only lever that does not need more clients is MTP:
# max_batch = max_decode_slots * (1 + mtp), so --mtp 4 turns 4 rows into 20.  With 384 experts, top-6 and
# 4 shards, a GPU sees B*6/4 pairs over 96 experts, so the share of weight reads saved goes 2.6 % at B=4
# to about 14 % at B=20.  The checkpoint carries the MTP weights (2,401 mtp.0.* tensors).
# DSV41_FP4_M1 puts one-token groups on cuda/fp4_gemv_m1.cu.  results/dense_m1_report.md left it off
# because at S=1 only 1-2 of 6 groups are local to a GPU and block count, not layout, is the limit -- a
# finding measured at batch 1, which is the case MTP changes.
# 2026-11-13: --mtp 4 made max_batch 20 and the server died in CUDA-graph capture -- the decode indexer
# builds [B, 1, max_c + 1] and at a 1M context that is 642 MiB more than GPU 3 had (334 MiB free).  MTP
# and a 1M window do not fit together on this machine; it would need a shorter max-seq-len or fewer slots.
# DSV41_FP4_M1=1 was tried on 2026-11-13 and reverted the same hour: single-stream decode fell from 29.8 to
# 2.4 tok/s AND the output was wrong ("sixt-one" for "sixty-one"), so the dedicated one-token GEMV does
# not just fail to help here, it computes the wrong thing.  results/dense_m1_report.md left it off for a
# reason stated as block count; whatever the reason, off is correct.
export DSV41_FP4_M1=0
# DSV41_B1_LOOP_MAX=0 disables the B=1 loop added on 2026-11-11.  It was meant to avoid the batched
# graph's padding to max_batch, and on its own numbers it worked (2 slots 6.0 -> 14.3 tok/s each).  But on
# 2026-11-13, with four slots live, the decoded text came out corrupted ("sixt-one" for "sixty-one")
# while a single slot stayed correct: stepping the dedicated B=1 runtime once per slot mixes state between
# them somewhere beyond the logits buffer that is already cloned.  Correctness first; the padding waste
# comes back with it.
export DSV41_B1_LOOP_MAX=0
# DSV41_EP_TRACE=1 collects per-layer device timestamps, read back from /api/ep-trace.  It is a
# measurement, not a setting: it stamps every layer on every step, so it stays off in production and is
# turned on only for a run that is going to read /api/ep-trace afterwards.  What the 2026-11-14 trace
# found, so nobody has to take it again to answer the same question: of 2109 us a layer, attention plus
# the hidden-compression path is 1773 us (84%), the local expert GEMMs are 172 us, waiting for peer
# partials 73 us and the activation multicast 29 us.  Expert-parallel communication is therefore not the
# bottleneck, and neither is expert arithmetic - fewer bits per expert weight, or giving up expert
# sharding, both target the small term.  Attention is where the time is.
export DSV41_EP_TRACE=0

# Load from /mnt/ssd, never /mnt/raid6.  The RAID6 array is SMR and the loader is disk-bound on it: reading this
# checkpoint from there ran at 55-78 MiB/s, about 120 s per layer, so a restart took an hour against about 80 s
# from the SSD page cache.  Prefetching the shards in parallel makes it worse, not better (55 -> 40 MiB/s).
# /mnt/raid6/models/DeepSeek-V4.1-Flash-1017-abliterated holds the same 48 shards and the same 475.3 GiB as the
# default below; it is a copy, not the production model, and nothing should be served from it.
DEFAULT_CKPT="/mnt/ssd/models/DeepSeek-V4.1-Flash-Abliterated"
if [ ! -d "$DEFAULT_CKPT" ]; then
    DEFAULT_CKPT="/mnt/ssd/models/DeepSeek-V4.1-Flash-1017"
fi
CKPT="${DSV41_CKPT:-$DEFAULT_CKPT}"
echo "[launcher] ckpt=$CKPT (DSV41_CKPT ${DSV41_CKPT:+set}${DSV41_CKPT:-unset, using the default})" >&2

# Expert placement, rebalanced 2026-11-04 from the /api/memory breakdown.  --ep-shards maps positionally to
# --devices, so this is cuda:2=92, cuda:3=100, cuda:0=97, cuda:1=95.  Before (92,95,99,98) the free VRAM was
# 3.10 / 5.64 / 1.53 / 1.40 GiB: the two GPUs with the most experts had the least room, and CUDA-graph capture for a
# 1M profile died there wanting 2.0-2.5 GiB.  One expert shard costs about 0.6 GiB (measured: cuda:0 had 4 more
# shards than cuda:3 and 2.65 GiB more weights), so moving 2 off cuda:0 and 3 off cuda:1 onto cuda:3 should leave
# roughly 2.6-3.2 GiB free everywhere.
exec /home/shi3z/.local/bin/python -u -m dsv41.serve \
    --ckpt "$CKPT" \
    --devices 2,3,0,1 \
    --ep \
    --ep-shards 92,100,97,95 \
    --max-seq-len 131072 \
    --max-seqs 5 \
    --host 0.0.0.0 \
    --port 8000 \
    --mtp 0
