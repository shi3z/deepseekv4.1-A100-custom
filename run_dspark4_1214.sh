#!/usr/bin/env bash
# run_mtp_4gpu.sh: DeepSeek-V4.1 with MTP (DSpark) Speculative Decoding on 4x A100 GPUs
# Achieves ~85-93 tok/s single-stream decode throughput (1.35x - 1.45x speedup over standard decode)
set -eo pipefail

cd /mnt/ssdraid/git/deepseekv4.1

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# run_mtp4_4gpu.sh: run_mtp_4gpu.sh with 4 drafts per verify pass (the throughput optimum measured in
# results/lossless_ceiling_report.md) and the S=1 kernel flags (they apply to any 1-row step)
export DSV41_FP8_M1=1
export DSV41_FP4_M1=1
export DSV41_DECODE_LEAN=1
export DSV41_INDEX_FAST=1
export DSV41_FUSED_DENSE_CHAIN=1

# Bound context length to 64K to ensure sufficient VRAM headroom for DSpark on the last GPU
export DSV41_CACHE_INIT_TOKENS=32768
export DSV41_EP_PREALLOC_TOKENS=32768
export DSV41_EXACT_CACHE_GROW=1

# Concurrency: 1 speculative decode stream (slot 0: prefill scratchpad + slot 1: speculative decode)
export DSV41_MAX_SEQS=5

# Communication & cache speedups
export DSV41_EP_COMPACT_XQ=1
export DSV41_GPU_SLOT_CACHE=1
export DSV41_PREFIX_DEDUP_MIRRORS=1
export DSV41_CED=0  # exact prefill for everything (user decision 2026-10-05); =1 is the approximate CED tail for text prompts, images are always exact (results/image_crosstalk_report.md)
export DSV41_LOOP_DETECT=1
export DSV41_MIN_LOOP_MATCH=48
export DSV41_MIN_LOOP_CYCLE=1
export DSV41_REPETITION_PENALTY=1.05
export DSV41_FREQUENCY_PENALTY=0.02
export DSV41_PRESENCE_PENALTY=0.0
export DSV41_PENALTY_WINDOW=2048

# Unload threshold for long prompts (fallback to plain decode if prompt exceeds 64K)
export DSV41_MTP_LONG_PROMPT_LIMIT=65536
export DSV41_MTP_UNLOAD_ON_LONG=1

DEFAULT_CKPT="/mnt/ssd/models/DeepSeek-V4.1-Flash-1214-Abliterated-GGUF-full"   # scripts/gguf_to_dsv41.py --full
if [ ! -d "$DEFAULT_CKPT" ]; then
    DEFAULT_CKPT="/mnt/ssd/models/DeepSeek-V4.1-Flash"
fi
CKPT="${DSV41_CKPT:-$DEFAULT_CKPT}"

# Refuse to start on a checkpoint with zero-filled tensors (a truncated or corrupt download keeps its file
# size, so only the contents show it).  DSV41_SKIP_VERIFY=1 skips; scripts/verify_checkpoint.py has the hash check.
if [ "${DSV41_SKIP_VERIFY:-0}" != "1" ]; then
    { /home/shi3z/.local/bin/python -I scripts/verify_checkpoint.py structure "$CKPT" && /home/shi3z/.local/bin/python -I scripts/verify_checkpoint.py zeros "$CKPT"; } || { echo "checkpoint verification failed: $CKPT" >&2; exit 1; }
fi

# ARCHITECTURAL KEY FOR 4-GPU MTP:
# In a 4-GPU setup (--devices 2,3,0,1), DSpark lives entirely on the last GPU (cuda:1).
# We rebalance expert shards to 96,101,101,86 by default (cuda:1 keeps fewer experts than the rest; cuda:2 holds the
# embeddings and prefill scratch, and with 100 experts it ran out of memory on an 808-token prefill),
# freeing ~15.4 GiB of VRAM on cuda:1. This allows the 3 DSpark blocks (~13.3 GiB) and LM head
# to fit comfortably alongside the backbone layers without OOM.
exec /home/shi3z/.local/bin/python -u -m dsv41.serve \
    --ckpt "$CKPT" \
    --devices 2,3,0,1 \
    --ep \
    --ep-shards ${DSV41_EP_SHARDS:-96,101,101,86} \
    --max-seq-len 131072 \
    --max-seqs 5 \
    --host 0.0.0.0 \
    --port 8000 \
    --mtp 3
