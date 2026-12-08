#!/bin/bash
# "Center, no filter": mean-centered similarities (--pe_col_center) ranking a raw-top-k selection
# (--pe_gate_ablate none), budget-matched to the deployed frame count. LLaVA-Video, all 4 conditions.
set -e
set -o pipefail
source /share/miniconda3/etc/profile.d/conda.sh
conda activate llava
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
cd /share/mosaic
E=eval/exp/colcenter_noneraw_2026-09-07/llava
Q="llava_video"

leg () {  # $1=tag $2=task $3=data_path $4=extra_flags
  D="$E/$1"
  if [ -f "$D/DONE" ]; then echo "SKIP $1 (already done)"; return 0; fi
  mkdir -p "$D"
  echo "START $1 $(date -u +%FT%TZ)"
  stdbuf -oL -eL torchrun --standalone --nnodes=1 --nproc_per_node=4 -m mosaic_rag \
      --model_name "$Q" --task "$2" --data_path "$3" \
      --output_path "$D" --fps 1.0 --chunk_size 64 --n_retrieval 20 --checkpoint_every 10 \
      $4 --pe_gate_ablate none --pe_col_center 2>&1 | tee "$D/run.log"
  touch "$D/DONE"
  echo "END $1 $(date -u +%FT%TZ)"
}

leg vmme_sub   videomme ./data/VideoMME       "--mosaic"
leg vmme_nosub videomme ./data/VideoMME       "--mosaic --no_subtitle"
leg mlvu       mlvu     ./data/MLVU/MLVU      "--mosaic"
leg lvb        lvb      ./data/LongVideoBench "--enable_pe_retrieve --pe_frame_null --enable_decode --enable_event_order --enable_recur_count"
echo "ALL-DONE $(date -u +%FT%TZ)"
