#!/usr/bin/env bash
# Answer the LongVideoBench rows whose videos were unreadable in the published run.
#
# Six videos in the local copy were truncated or corrupt, so their 16 questions were skipped by the
# video-load guard and every LVB number to date covers 1321 of 1337 rows. After replacing those six
# files from the official archive, this runs exactly those 16 rows in the deployed LVB configuration.
#
# The LVB stack is passed explicitly (--logic only composes the VideoMME and MLVU stacks). Its
# composition is read off the published dump: PE retrieval fired on 561 rows, decode on all of them,
# and event_order / recur_count produced overrides; the 96-frame cap binds on only 30.5% of gated rows
# at 9.51 admitted concepts, which is possible only with the per-frame test on.
#
# These rows are answered under the CURRENT decode rule, which now carries the disagreement-arm
# plausibility floor the published run predates. They are therefore a provisional completion of the
# pool, not a substitute for a full-stack confirmation run.
#
# Usage: run_lvb_recovered.sh <gpu_a,gpu_b> <rdzv_port>
set -euo pipefail

GPUS="${1:?gpus}"; PORT="${2:?port}"
DATE=$(date +%Y-%m-%d)
OUT="eval/exp/lvb_recovered_q25_${DATE}"
FILTER=eval/lvb_recovered_ids.txt

[ -f "$FILTER" ] || { echo "missing allowlist $FILTER" >&2; exit 1; }
mkdir -p "$OUT"
tmux new-session -d -s "lvb_recov" \
  "cd /share/logic && CUDA_VISIBLE_DEVICES=${GPUS} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
   /share/miniconda3/envs/pe/bin/torchrun --rdzv-backend c10d --rdzv-endpoint localhost:${PORT} \
   --nnodes=1 --nproc_per_node=2 -m logic_rag \
   --model_name qwenvl25_7b --task lvb --data_path ./data/LongVideoBench --output_path ${OUT} \
   --enable_pe_retrieve --pe_frame_null --enable_decode --enable_event_order --enable_recur_count \
   --video_filter_file ${FILTER} 2>&1 | tee ${OUT}/run.log"
echo "launched lvb_recov -> ${OUT}"
