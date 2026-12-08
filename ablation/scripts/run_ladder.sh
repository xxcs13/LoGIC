#!/usr/bin/env bash
# One rung of the ablation ladder, or a no-subtitle cell, on all four GPUs.
#
# rung  uniform   frozen backbone, every module off (the like-for-like reference)
# rung  ret       + chance-referenced retrieval
# rung  retdec    + prior-contrastive decode
# rung  full      + structural operators (the deployed stack)
#
# The per-frame chance test is part of the deployed retrieval on VideoMME and LongVideoBench and is
# NOT used on MLVU, where it was measured to cost accuracy; the rungs follow the deployed composition.
#
# Usage: run_ladder.sh <videomme|mlvu|lvb> <qwenvl25_7b|qwenvl2_7b> <uniform|ret|retdec|full> <port> [nosub]
set -euo pipefail
TASK="${1:?task}"; MODEL="${2:?model}"; RUNG="${3:?rung}"; PORT="${4:?port}"; NOSUB="${5:-}"
DATE=$(date +%Y-%m-%d); TAG=$([ "$MODEL" = "qwenvl25_7b" ] && echo q25 || echo q2vl)
SUF=$([ -n "$NOSUB" ] && echo "_nosub" || echo "")
OUT="eval/exp/lad_${TASK}_${RUNG}${SUF}_${TAG}_${DATE}"
case "$TASK" in
  videomme) DATA=./data/VideoMME;       FN="--pe_frame_null" ;;
  mlvu)     DATA=./data/MLVU/MLVU;      FN="" ;;
  lvb)      DATA=./data/LongVideoBench; FN="--pe_frame_null" ;;
  *) echo "unknown task $TASK" >&2; exit 1 ;;
esac
case "$RUNG" in
  uniform) FLAGS="" ;;
  ret)     FLAGS="--enable_pe_retrieve $FN" ;;
  retdec)  FLAGS="--enable_pe_retrieve $FN --enable_decode" ;;
  full)    case "$TASK" in
             videomme) FLAGS="--logic" ;;
             mlvu)     FLAGS="--logic" ;;
             lvb)      FLAGS="--enable_pe_retrieve $FN --enable_decode --enable_event_order --enable_recur_count" ;;
           esac ;;
  *) echo "unknown rung $RUNG" >&2; exit 1 ;;
esac
[ -n "$NOSUB" ] && FLAGS="$FLAGS --no_subtitle"
mkdir -p "$OUT"
tmux new-session -d -s "lad_${TASK}_${RUNG}${SUF}_${TAG}" \
  "CUDA_VISIBLE_DEVICES=0,1,2,3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
   /share/miniconda3/envs/pe/bin/torchrun --rdzv-backend c10d --rdzv-endpoint localhost:${PORT} \
   --nnodes=1 --nproc_per_node=4 -m logic_rag \
   --model_name ${MODEL} --task ${TASK} --data_path ${DATA} --output_path ${OUT} \
   ${FLAGS} 2>&1 | tee ${OUT}/run.log"
echo "launched lad_${TASK}_${RUNG}${SUF}_${TAG} -> ${OUT}  [flags: ${FLAGS:-none}]"
