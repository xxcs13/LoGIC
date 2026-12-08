#!/bin/bash
set -e
source /share/miniconda3/etc/profile.d/conda.sh
conda activate pe
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
cd /share/mosaic
B=eval/exp/cell4_2026-07-22
run_leg () {  # $1=model $2=task $3=data_path $4=tag
  if grep -qx "LEG-DONE $4" "$B/legs.log" 2>/dev/null; then echo "skip completed leg $4"; return 0; fi
  D="$B/$4"; mkdir -p "$D"
  stdbuf -oL -eL torchrun --standalone --nnodes=1 --nproc_per_node=4 -m mosaic_rag \
      --model_name "$1" --task "$2" --data_path "$3" \
      --output_path "$D" --fps 1.0 --chunk_size 64 --n_retrieval 20 --checkpoint_every 10 \
      --mosaic 2>&1 | tee "$D/run.log"
  echo "LEG-DONE $4" >> "$B/legs.log"
}
run_leg qwenvl25_7b videomme ./data/VideoMME    vmme_q25
run_leg qwenvl25_7b mlvu     ./data/MLVU/MLVU  mlvu_q25
run_leg qwenvl2_7b  videomme ./data/VideoMME   vmme_q2vl
run_leg qwenvl2_7b  mlvu     ./data/MLVU/MLVU  mlvu_q2vl
echo "ALL-LEGS-DONE" >> "$B/legs.log"
