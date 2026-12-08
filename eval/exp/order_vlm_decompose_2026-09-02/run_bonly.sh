#!/bin/bash
# The split-decomposition arm on the cells not yet covered: LLaVA-Video on MLVU, and all three hosts on
# VideoMME and LongVideoBench. Each benchmark is restricted to the rows that can differ — MLVU to its
# `order` category, the other two to the videos carrying an ordering-intent question — since both
# decomposition sources sit behind the same intent gate and rows outside it no-op identically.
# LLaVA-Video's adapter needs the `llava` environment; the Qwen hosts run under `pe`.
set -o pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
cd /share/mosaic
E=eval/exp/order_vlm_decompose_2026-09-02
B=$E/ab
LVBFLAGS="--enable_pe_retrieve --pe_frame_null --enable_decode --enable_event_order --enable_recur_count"

leg () {  # $1=env $2=model $3=task $4=data $5=selector $6=stackflags $7=tag $8=gpus
  if grep -qx "DONE $7" "$B/legs.log" 2>/dev/null; then echo "skip $7"; return 0; fi
  D="$B/$7"; mkdir -p "$D"
  (
    source /share/miniconda3/etc/profile.d/conda.sh
    conda activate "$1"
    CUDA_VISIBLE_DEVICES=$8 stdbuf -oL -eL torchrun --standalone --nnodes=1 --nproc_per_node=2 \
        --rdzv-backend=c10d --rdzv-endpoint=localhost:0 -m mosaic_rag \
        --model_name "$2" --task "$3" --data_path "$4" $5 \
        --output_path "$D" --fps 1.0 --chunk_size 64 --n_retrieval 20 --checkpoint_every 10 \
        $6 --order_vlm_decompose 2>&1 | tee "$D/run.log"
  )
  if [ -n "$(find "$D" -name output.json 2>/dev/null)" ]; then
    echo "DONE $7" >> "$B/legs.log"
  else
    echo "FAILED $7" >> "$B/legs.log"
  fi
}

VMME_SEL="--video_filter_file $E/vmme_order_videos.txt"
LVB_SEL="--video_filter_file $E/lvb_order_videos.txt"

leg pe qwenvl25_7b videomme ./data/VideoMME "$VMME_SEL" "--mosaic" b_vmme_q25 0,1 &
leg pe qwenvl2_7b  videomme ./data/VideoMME "$VMME_SEL" "--mosaic" b_vmme_q2vl 2,3 &
wait
leg pe qwenvl25_7b lvb ./data/LongVideoBench "$LVB_SEL" "$LVBFLAGS" b_lvb_q25 0,1 &
leg pe qwenvl2_7b  lvb ./data/LongVideoBench "$LVB_SEL" "$LVBFLAGS" b_lvb_q2vl 2,3 &
wait
leg llava llava_video mlvu     ./data/MLVU/MLVU "--task_filter order" "--mosaic" b_mlvu_lv 0,1 &
leg llava llava_video videomme ./data/VideoMME  "$VMME_SEL"           "--mosaic" b_vmme_lv 2,3 &
wait
leg llava llava_video lvb ./data/LongVideoBench "$LVB_SEL" "$LVBFLAGS" b_lvb_lv 0,1
echo "BONLY-DONE" >> "$B/legs.log"
