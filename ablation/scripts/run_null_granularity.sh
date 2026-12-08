#!/usr/bin/env bash
# Chance-reference GRANULARITY arms.
#
# The reference is applied at two granularities that answer different questions:
#   concept-level  is this concept's whole similarity profile peakier than chance?
#   frame-level    which individual frames of this concept clear chance?
# In the deployed code the frame-level test REPLACES the concept-level one (the frame_null branch
# short-circuits the weak filter), so the two have never run together, and the frame-level test has
# never been deployed on MLVU. These arms close both gaps.
#
#   arm  term      concept-level only          (MLVU's deployed rule)
#   arm  frame     frame-level only            (VideoMME's deployed rule)
#   arm  compose   both: concept decides which concepts survive, frame decides which of their frames
#
# Usage: run_null_granularity.sh <videomme|mlvu> <term|frame|compose> <gpu_a,gpu_b> <rdzv_port>
set -euo pipefail

TASK="${1:?task}"; ARM="${2:?arm}"; GPUS="${3:?gpus}"; PORT="${4:?port}"
DATE=$(date +%Y-%m-%d)
OUT="eval/exp/nullgran_${TASK}_${ARM}_q25_${DATE}"
case "$TASK" in
  videomme) DATA=./data/VideoMME ;;
  mlvu)     DATA=./data/MLVU/MLVU ;;
  *) echo "unknown task $TASK" >&2; exit 1 ;;
esac
case "$ARM" in
  term)    FLAGS="" ;;
  frame)   FLAGS="--pe_frame_null" ;;
  compose) FLAGS="--pe_frame_null --pe_null_compose" ;;
  *) echo "unknown arm $ARM" >&2; exit 1 ;;
esac

# --logic sets the per-benchmark stack; the granularity flags are applied on top, so the arm differs
# from the deployed configuration in exactly the chance-reference granularity and nothing else.
mkdir -p "$OUT"
tmux new-session -d -s "ng_${TASK}_${ARM}" \
  "cd /share/logic && CUDA_VISIBLE_DEVICES=${GPUS} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
   /share/miniconda3/envs/pe/bin/torchrun --rdzv-backend c10d --rdzv-endpoint localhost:${PORT} \
   --nnodes=1 --nproc_per_node=2 -m logic_rag \
   --model_name qwenvl25_7b --task ${TASK} --data_path ${DATA} --output_path ${OUT} \
   --logic ${FLAGS} 2>&1 | tee ${OUT}/run.log"
echo "launched ng_${TASK}_${ARM} -> ${OUT}"
