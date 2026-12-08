#!/bin/bash
# The LLaVA-Video legs of the decomposition A/B. Its adapter needs the `llava` environment, which also
# carries the Perception Encoder; the other hosts run under `pe`. Success is taken from the pipeline's
# own exit status, not tee's, so a failed leg is never marked done.
set -o pipefail
source /share/miniconda3/etc/profile.d/conda.sh
conda activate llava
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
cd /share/mosaic
E=eval/exp/order_vlm_decompose_2026-09-02
B=$E/ab
leg () {  # $1=task $2=data $3=selector $4=stackflags $5=armflag $6=tag $7=gpus
  if grep -qx "DONE $6" "$B/legs.log" 2>/dev/null; then echo "skip $6"; return 0; fi
  D="$B/$6"; mkdir -p "$D"
  if CUDA_VISIBLE_DEVICES=$7 stdbuf -oL -eL torchrun --standalone --nnodes=1 --nproc_per_node=2 \
      --rdzv-backend=c10d --rdzv-endpoint=localhost:0 -m mosaic_rag \
      --model_name llava_video --task "$1" --data_path "$2" $3 \
      --output_path "$D" --fps 1.0 --chunk_size 64 --n_retrieval 20 --checkpoint_every 10 \
      $4 $5 2>&1 | tee "$D/run.log"; then
    echo "DONE $6" >> "$B/legs.log"
  else
    echo "FAILED $6" >> "$B/legs.log"
  fi
}
pair () {  # $1=task $2=data $3=selector $4=stackflags $5=tagbase
  leg "$1" "$2" "$3" "$4" ""                      "a_$5" 0,1 &
  leg "$1" "$2" "$3" "$4" "--order_vlm_decompose" "b_$5" 2,3 &
  wait
}
LVBFLAGS="--enable_pe_retrieve --pe_frame_null --enable_decode --enable_event_order --enable_recur_count"
pair mlvu     ./data/MLVU/MLVU      "--task_filter order"                              "--mosaic"   mlvu_lv
pair videomme ./data/VideoMME       "--video_filter_file $E/vmme_order_videos.txt"     "--mosaic"   vmme_lv
pair lvb      ./data/LongVideoBench "--video_filter_file $E/lvb_order_videos.txt"      "$LVBFLAGS"  lvb_lv
echo "LLAVA-DONE" >> "$B/legs.log"
