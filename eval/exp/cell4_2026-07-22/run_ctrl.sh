#!/bin/bash
set -e
source /share/miniconda3/etc/profile.d/conda.sh
conda activate pe
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
cd /share/mosaic
B=eval/exp/cell4_2026-07-22
mkdir -p "$B/$1"
stdbuf -oL -eL torchrun --standalone --nnodes=1 --nproc_per_node=4 -m mosaic_rag \
    --model_name qwenvl25_7b --task videomme --data_path ./data/VideoMME \
    --output_path "$B/$1" --fps 1.0 --chunk_size 64 --n_retrieval 20 --checkpoint_every 10 \
    --video_filter_file "$B/flip_videos.txt" \
    --mosaic 2>&1 | tee "$B/$1/run.log"
echo "CTRL-DONE $1" >> "$B/legs.log"
