#!/usr/bin/env bash
# Retrieval gate ladder at a MATCHED frame budget.
#
#   arm  none      raw top-k, no chance reference anywhere
#   arm  term      concept-level chance reference only
#   arm  deployed  concept-level + frame-level reference (already measured; no run needed)
#
# Every arm feeds the same number of frames per question as the deployed rule, because the fed frame
# count is the dominant variable in this system and letting it float would re-measure the count rather
# than the reference. Isolates what the chance reference contributes to WHICH frames are selected.
#
# Usage: run_gate_ablation.sh <videomme|mlvu|lvb> <none|term> <gpu_a,gpu_b> <rdzv_port>
set -euo pipefail

TASK="${1:?task}"; ARM="${2:?arm}"; GPUS="${3:?gpus}"; PORT="${4:?port}"
DATE=$(date +%Y-%m-%d)
NAME="gateabl_${TASK}_${ARM}_q25_${DATE}"
OUT="eval/exp/${NAME}"
case "$TASK" in
  videomme) DATA=./data/VideoMME ;;
  mlvu)     DATA=./data/MLVU/MLVU ;;
  lvb)      DATA=./data/LongVideoBench ;;
  *) echo "unknown task $TASK" >&2; exit 1 ;;
esac

mkdir -p "$OUT"
tmux new-session -d -s "ga_${TASK}_${ARM}" \
  "cd /share/logic && CUDA_VISIBLE_DEVICES=${GPUS} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
   /share/miniconda3/envs/pe/bin/torchrun --rdzv-backend c10d --rdzv-endpoint localhost:${PORT} \
   --nnodes=1 --nproc_per_node=2 -m logic_rag \
   --model_name qwenvl25_7b --task ${TASK} --data_path ${DATA} --output_path ${OUT} \
   --logic --pe_gate_ablate ${ARM} 2>&1 | tee ${OUT}/run.log"
echo "launched ga_${TASK}_${ARM} -> ${OUT}"
