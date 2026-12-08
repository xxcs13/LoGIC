#!/bin/bash
set -e
source /share/miniconda3/etc/profile.d/conda.sh
conda activate pe
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
cd /share/mosaic
B=eval/exp/order_vlm_decompose_2026-09-02/ab
run () {  # $1=model $2=tag $3=gpus
  D="$B/$2"; mkdir -p "$D"
  CUDA_VISIBLE_DEVICES=$3 stdbuf -oL -eL torchrun --standalone --nnodes=1 --nproc_per_node=2 \
      --rdzv-backend=c10d --rdzv-endpoint=localhost:0 -m mosaic_rag \
      --model_name "$1" --task mlvu --data_path ./data/MLVU/MLVU --task_filter order \
      --output_path "$D" --fps 1.0 --chunk_size 64 --n_retrieval 20 --checkpoint_every 10 \
      --mosaic --order_vlm_decompose 2>&1 | tee "$D/run.log"
}
run qwenvl25_7b b_q25_gated 0,1 &
run qwenvl2_7b  b_q2vl_gated 2,3 &
wait
echo GATED-DONE >> "$B/legs.log"
