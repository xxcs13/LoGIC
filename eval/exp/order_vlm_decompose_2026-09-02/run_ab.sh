#!/bin/bash
# Deployment A/B of the ordering decomposition on the MLVU order subset, deployed stack (--mosaic).
# Arm A parses the events with the regex parser; arm B takes them from a host-VLM forward. The subset is
# the whole difference between the arms on MLVU: every ordering-intent row in the benchmark is an
# `order` row, so the other categories are byte-identical either way.
# Arm A doubles as the reproduction check against the existing 4-cell dump.
set -e
source /share/miniconda3/etc/profile.d/conda.sh
conda activate pe
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
cd /share/mosaic
B=eval/exp/order_vlm_decompose_2026-09-02/ab

run_leg () {  # $1=model $2=tag $3=extra flags $4=gpus $5=nproc
  if grep -qx "LEG-DONE $2" "$B/legs.log" 2>/dev/null; then echo "skip $2"; return 0; fi
  D="$B/$2"; mkdir -p "$D"
  CUDA_VISIBLE_DEVICES=$4 stdbuf -oL -eL torchrun --standalone --nnodes=1 --nproc_per_node=$5 \
      --rdzv-backend=c10d --rdzv-endpoint=localhost:0 -m mosaic_rag \
      --model_name "$1" --task mlvu --data_path ./data/MLVU/MLVU --task_filter order \
      --output_path "$D" --fps 1.0 --chunk_size 64 --n_retrieval 20 --checkpoint_every 10 \
      --mosaic $3 2>&1 | tee "$D/run.log"
  echo "LEG-DONE $2" >> "$B/legs.log"
}

# Both arms of one model run side by side on two GPUs each, so a leg pair shares one environment.
mkdir -p "$B"
run_leg qwenvl25_7b a_q25 ""                       0,1 2 &
run_leg qwenvl25_7b b_q25 "--order_vlm_decompose"  2,3 2 &
wait
run_leg qwenvl2_7b  a_q2vl ""                       0,1 2 &
run_leg qwenvl2_7b  b_q2vl "--order_vlm_decompose"  2,3 2 &
wait
echo "ALL-LEGS-DONE" >> "$B/legs.log"
