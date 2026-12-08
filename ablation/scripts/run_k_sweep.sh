#!/usr/bin/env bash
# Per-sub-query top-k arm. k is a capacity parameter, not a decision threshold: it bounds how many
# frames a concept may nominate before the chance reference decides which of them are evidence.
# The deployed value is 16. This arm measures whether a different value transfers across benchmarks,
# which is what separates an insensitive capacity bound from a benchmark-tuned constant.
#
# Usage: run_k_sweep.sh <videomme|mlvu> <k> <gpu_a,gpu_b> <rdzv_port>
set -euo pipefail
TASK="${1:?task}"; K="${2:?k}"; GPUS="${3:?gpus}"; PORT="${4:?port}"
DATE=$(date +%Y-%m-%d)
OUT="eval/exp/k${K}_${TASK}_q25_${DATE}"
case "$TASK" in
  videomme) DATA=./data/VideoMME ;;
  mlvu)     DATA=./data/MLVU/MLVU ;;
  *) echo "unknown task $TASK" >&2; exit 1 ;;
esac
mkdir -p "$OUT"
tmux new-session -d -s "k${K}_${TASK}" \
  "CUDA_VISIBLE_DEVICES=${GPUS} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
   /share/miniconda3/envs/pe/bin/torchrun --rdzv-backend c10d --rdzv-endpoint localhost:${PORT} \
   --nnodes=1 --nproc_per_node=2 -m logic_rag \
   --model_name qwenvl25_7b --task ${TASK} --data_path ${DATA} --output_path ${OUT} \
   --logic --pe_k_per_term ${K} 2>&1 | tee ${OUT}/run.log"
echo "launched k${K}_${TASK} -> ${OUT}"
