#!/bin/bash
# Pilot: does overall accuracy move if the chance-null direction count (--pe_null_ndirs, default 64)
# is raised to 256 / 1024? Qwen2.5-VL only, all 4 deployed conditions (VideoMME w/sub, VideoMME
# w/o-sub, MLVU, LVB). Byte-identical at ndirs=64 already verified offline; this is the real-deployment
# check per the user's request. Sequential (single node, 4 GPUs, all legs use all 4).
set -e
set -o pipefail
source /share/miniconda3/etc/profile.d/conda.sh
conda activate pe
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
cd /share/mosaic
E=eval/exp/nulldirs_pilot_q25_2026-09-06
Q="qwenvl25_7b"

leg () {  # $1=tag $2=task $3=data_path $4=extra_flags $5=ndirs
  D="$E/$1_ndirs$5"
  if [ -f "$D/DONE" ]; then echo "SKIP $1_ndirs$5 (already done)"; return 0; fi
  mkdir -p "$D"
  echo "START $1_ndirs$5 $(date -u +%FT%TZ)"
  stdbuf -oL -eL torchrun --standalone --nnodes=1 --nproc_per_node=4 -m mosaic_rag \
      --model_name "$Q" --task "$2" --data_path "$3" \
      --output_path "$D" --fps 1.0 --chunk_size 64 --n_retrieval 20 --checkpoint_every 10 \
      $4 --pe_null_ndirs "$5" 2>&1 | tee "$D/run.log"
  touch "$D/DONE"
  echo "END $1_ndirs$5 $(date -u +%FT%TZ)"
}

for N in 256 1024; do
  leg vmme_sub   videomme ./data/VideoMME         "--mosaic"                                                                      "$N"
  leg vmme_nosub videomme ./data/VideoMME         "--mosaic --no_subtitle"                                                        "$N"
  leg mlvu       mlvu     ./data/MLVU/MLVU        "--mosaic"                                                                      "$N"
  leg lvb        lvb      ./data/LongVideoBench   "--enable_pe_retrieve --pe_frame_null --enable_decode --enable_event_order --enable_recur_count" "$N"
done
echo "ALL-DONE $(date -u +%FT%TZ)"
