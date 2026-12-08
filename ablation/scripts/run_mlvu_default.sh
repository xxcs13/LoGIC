#!/usr/bin/env bash
# MLVU under the current deployed configuration. Serves two purposes at once: it confirms the cost of
# removing the count sweep's clamp (now absent from the deployed path), and it provides a
# CONTEMPORANEOUS baseline, which the frozen 2026-07-24 reference can no longer be — its untouched rows
# have been measured drifting against every later arm.
# Usage: run_mlvu_default.sh <gpu_a,gpu_b> <rdzv_port>
set -euo pipefail
GPUS="${1:?gpus}"; PORT="${2:?port}"; DATE=$(date +%Y-%m-%d)
OUT="eval/exp/mlvu_default_q25_${DATE}"
mkdir -p "$OUT"
tmux new-session -d -s "mlvu_default" \
  "CUDA_VISIBLE_DEVICES=${GPUS} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
   /share/miniconda3/envs/pe/bin/torchrun --rdzv-backend c10d --rdzv-endpoint localhost:${PORT} \
   --nnodes=1 --nproc_per_node=2 -m logic_rag \
   --model_name qwenvl25_7b --task mlvu --data_path ./data/MLVU/MLVU --output_path ${OUT} \
   --logic 2>&1 | tee ${OUT}/run.log"
echo "launched mlvu_default -> ${OUT}"
