#!/usr/bin/env bash
# Final-configuration confirmation deployment, all four GPUs.
#
# The deployed stack now differs from the numbers currently in the paper by three adopted changes:
# DSP removed, the decode disagreement arm given the same plausibility floor as the agreement arm, and
# the count operator's granularity-sweep clamp removed. This re-measures every cell under one
# configuration so the paper reports a single consistent stack.
#
# LongVideoBench additionally covers all 1337 rows for the first time: six videos in the local copy
# were truncated and have been replaced from the official archive, so the 16 rows the video-load guard
# used to skip are now answerable.
#
# Usage: run_final_confirm.sh <videomme|mlvu|lvb> <qwenvl25_7b|qwenvl2_7b> <rdzv_port>
set -euo pipefail
TASK="${1:?task}"; MODEL="${2:?model}"; PORT="${3:?port}"; DATE=$(date +%Y-%m-%d)
TAG=$([ "$MODEL" = "qwenvl25_7b" ] && echo q25 || echo q2vl)
OUT="eval/exp/final_${TASK}_${TAG}_${DATE}"
case "$TASK" in
  videomme) DATA=./data/VideoMME;        FLAGS="--logic" ;;
  mlvu)     DATA=./data/MLVU/MLVU;       FLAGS="--logic" ;;
  # LVB never used --logic; its stack is the explicit union, confirmed from the published dump.
  lvb)      DATA=./data/LongVideoBench;  FLAGS="--enable_pe_retrieve --pe_frame_null --enable_decode --enable_event_order --enable_recur_count" ;;
  *) echo "unknown task $TASK" >&2; exit 1 ;;
esac
mkdir -p "$OUT"
tmux new-session -d -s "final_${TASK}_${TAG}" \
  "CUDA_VISIBLE_DEVICES=0,1,2,3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
   /share/miniconda3/envs/pe/bin/torchrun --rdzv-backend c10d --rdzv-endpoint localhost:${PORT} \
   --nnodes=1 --nproc_per_node=4 -m logic_rag \
   --model_name ${MODEL} --task ${TASK} --data_path ${DATA} --output_path ${OUT} \
   ${FLAGS} 2>&1 | tee ${OUT}/run.log"
echo "launched final_${TASK}_${TAG} -> ${OUT}"
