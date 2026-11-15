#!/bin/bash
# TEMPORARY measurement profile: does DSpark drafting pay off on 4xA100?
#
# The batched server never reaches the speculative path -- generate_stream only falls back to generate()
# (which dispatches to _generate_mtp_locked) when max_seqs <= 1.  So this profile runs ONE sequence with
# --mtp 4 and no DSV41_SLOT_CAPS, which makes max_batch = 1 + mtp = 5: exactly the batch the production
# profile already captures, so there is no extra VRAM and no repeat of the --mtp 4 OOM (that one came from
# max_batch = max_decode_slots * (1 + mtp) = 20 under the slot layout).
#
# 32K context, not 1M: the measurement uses short prompts, and it keeps the indexer's buffers small.
# Restore run_1m_6slots.sh when the measurement is done.
set -u
cd /mnt/ssdraid/git/deepseekv4.1
export PYTHONUNBUFFERED=1
export DSV41_PREFILL_SEGMENT_TOKENS=8192
export DSV41_CED=1
export DSV41_FP4_M1=0
export DSV41_B1_LOOP_MAX=0
export DSV41_EP_TRACE=0
export DSV41_INDEX_BF16=1
if [ -n "${PROBE_CAPS:-}" ]; then export DSV41_SLOT_CAPS="$PROBE_CAPS"; else unset DSV41_SLOT_CAPS; fi
unset DSV41_PREFIX_CACHE_DIR
CKPT="/mnt/ssd/models/DeepSeek-V4.1-Flash-Abliterated"
echo "[spec-probe] single sequence, --mtp 4, 32K context, DSpark on cuda:7" >&2
exec /home/shi3z/.local/bin/python -u -m dsv41.serve \
    --ckpt "$CKPT" \
    --devices 2,3,0,1 \
    --ep \
    --ep-shards 92,100,97,95 \
    --max-seq-len ${PROBE_CTX:-32768} \
    --max-seqs ${PROBE_SEQS:-1} \
    --mtp ${PROBE_MTP:-4} \
    --mtp-device 7 \
    --host 127.0.0.1 \
    --port 8000
