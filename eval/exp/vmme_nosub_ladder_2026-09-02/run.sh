#!/bin/bash
# The missing no-subtitle rungs of the VideoMME ablation ladder: uniform, retrieval and
# retrieval+decode, for all three hosts. The deployed rung already exists for each host.
#
# Rung flags follow ablation/scripts/run_ladder.sh, which the deployed ladder was produced with;
# VideoMME carries --pe_frame_null in every retrieval rung.
#
# Ordering matters: uniform touches no frame embeddings at all, and 389 of the 900 VideoMME videos are
# not in the frame-embedding cache, so exactly one retrieval leg runs alone to build them before any
# legs share the cache concurrently.
#
# LLaVA-Video's adapter needs the `llava` environment; the Qwen hosts run under `pe`.
set -o pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
cd /share/mosaic
B=eval/exp/vmme_nosub_ladder_2026-09-02
mkdir -p "$B"
LOG="$B/legs.log"

flags () {  # $1=rung
  case "$1" in
    uniform) echo "" ;;
    ret)     echo "--enable_pe_retrieve --pe_frame_null" ;;
    retdec)  echo "--enable_pe_retrieve --pe_frame_null --enable_decode" ;;
  esac
}

leg () {  # $1=env $2=model $3=rung $4=gpus $5=nproc
  TAG="$3_$2"
  if grep -qx "DONE $TAG" "$LOG" 2>/dev/null; then echo "skip $TAG"; return 0; fi
  D="$B/$TAG"; mkdir -p "$D"
  (
    source /share/miniconda3/etc/profile.d/conda.sh
    conda activate "$1"
    CUDA_VISIBLE_DEVICES=$4 stdbuf -oL -eL torchrun --standalone --nnodes=1 --nproc_per_node=$5 \
        --rdzv-backend=c10d --rdzv-endpoint=localhost:0 -m mosaic_rag \
        --model_name "$2" --task videomme --data_path ./data/VideoMME \
        --output_path "$D" --fps 1.0 --chunk_size 64 --n_retrieval 20 --checkpoint_every 25 \
        --no_subtitle $(flags "$3") 2>&1 | tee "$D/run.log"
  )
  if [ -n "$(find "$D" -name output.json 2>/dev/null)" ]; then
    echo "DONE $TAG" >> "$LOG"
  else
    echo "FAILED $TAG" >> "$LOG"
  fi
}

# 1. uniform — no frame embeddings involved
leg pe    qwenvl25_7b uniform 0,1 2 &
leg pe    qwenvl2_7b  uniform 2,3 2 &
wait
leg llava llava_video uniform 0,1,2,3 4

# 2. one retrieval leg alone, to build the missing frame embeddings before any sharing
leg pe    qwenvl25_7b ret 0,1,2,3 4

# 3. the remaining retrieval rungs, cache now warm
leg pe    qwenvl2_7b  ret 0,1 2 &
leg llava llava_video ret 2,3 2 &
wait

# 4. retrieval + decode
leg pe    qwenvl25_7b retdec 0,1 2 &
leg pe    qwenvl2_7b  retdec 2,3 2 &
wait
leg llava llava_video retdec 0,1,2,3 4

echo "LADDER-DONE" >> "$LOG"
