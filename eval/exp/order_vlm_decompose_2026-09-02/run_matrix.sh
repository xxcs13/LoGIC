#!/bin/bash
# Deployment A/B of the ordering decomposition across the remaining cells: LLaVA-Video on MLVU, and all
# three hosts on VideoMME and LongVideoBench. Arm A is the regex parser, arm B the split decomposition.
# Each benchmark is restricted to the rows that can differ: MLVU to its `order` category, the other two
# to the videos carrying an ordering-intent question. Rows outside those are byte-identical either way,
# since both decomposition sources sit behind the same intent gate.
set -e
source /share/miniconda3/etc/profile.d/conda.sh
conda activate pe
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
cd /share/mosaic
E=eval/exp/order_vlm_decompose_2026-09-02
B=$E/ab
MOSAIC="--mosaic"
LVBFLAGS="--enable_pe_retrieve --pe_frame_null --enable_decode --enable_event_order --enable_recur_count"

leg () {  # $1=model $2=task $3=data $4=selector $5=stackflags $6=armflag $7=tag $8=gpus
  if grep -qx "DONE $7" "$B/legs.log" 2>/dev/null; then echo "skip $7"; return 0; fi
  D="$B/$7"; mkdir -p "$D"
  CUDA_VISIBLE_DEVICES=$8 stdbuf -oL -eL torchrun --standalone --nnodes=1 --nproc_per_node=2 \
      --rdzv-backend=c10d --rdzv-endpoint=localhost:0 -m mosaic_rag \
      --model_name "$1" --task "$2" --data_path "$3" $4 \
      --output_path "$D" --fps 1.0 --chunk_size 64 --n_retrieval 20 --checkpoint_every 10 \
      $5 $6 2>&1 | tee "$D/run.log"
  echo "DONE $7" >> "$B/legs.log"
}

pair () {  # $1=model $2=task $3=data $4=selector $5=stackflags $6=tagbase
  leg "$1" "$2" "$3" "$4" "$5" ""                       "a_$6" 0,1 &
  leg "$1" "$2" "$3" "$4" "$5" "--order_vlm_decompose"  "b_$6" 2,3 &
  wait
}

MLVU_SEL="--task_filter order"
VMME_SEL="--video_filter_file $E/vmme_order_videos.txt"
LVB_SEL="--video_filter_file $E/lvb_order_videos.txt"

pair llava_video mlvu ./data/MLVU/MLVU     "$MLVU_SEL" "$MOSAIC"   mlvu_lv
pair qwenvl25_7b videomme ./data/VideoMME  "$VMME_SEL" "$MOSAIC"   vmme_q25
pair qwenvl2_7b  videomme ./data/VideoMME  "$VMME_SEL" "$MOSAIC"   vmme_q2vl
pair llava_video videomme ./data/VideoMME  "$VMME_SEL" "$MOSAIC"   vmme_lv
pair qwenvl25_7b lvb ./data/LongVideoBench "$LVB_SEL"  "$LVBFLAGS" lvb_q25
pair qwenvl2_7b  lvb ./data/LongVideoBench "$LVB_SEL"  "$LVBFLAGS" lvb_q2vl
pair llava_video lvb ./data/LongVideoBench "$LVB_SEL"  "$LVBFLAGS" lvb_lv
echo "MATRIX-DONE" >> "$B/legs.log"
