#!/usr/bin/env bash
# Queue the MLVU side of the chance-reference ladder behind whatever is already on GPUs 2,3.
#
# MLVU currently has only its deployed point (concept-level reference). To read the same ladder as
# VideoMME we need the raw top-k arm at a matched budget, and the composed-granularity arm. Each waits
# for the previous run's result.json so the two GPUs are never oversubscribed.
#
# Order:
#   1. (already running) nullgran_mlvu_frame     frame-level granularity
#   2. gateabl_mlvu_none                          raw top-k at the deployed frame budget
#   3. nullgran_mlvu_compose                      both granularities composed
#
# Usage: queue_mlvu_ladder.sh   (runs detached; poll eval/exp/ for results)
set -uo pipefail
cd /share/logic

wait_for () {  # wait_for <result.json path> <tmux session that produces it>
  local f="$1" s="$2"
  until [ -f "$f" ]; do
    tmux has-session -t "$s" 2>/dev/null || { echo "$(date +%T) $s ended without $f"; return 1; }
    sleep 300
  done
  echo "$(date +%T) done: $f"
}

echo "$(date +%T) waiting for the frame-level MLVU arm to release GPUs 2,3"
wait_for eval/exp/nullgran_mlvu_frame_q25_$(date +%Y-%m-%d)/qwenvl25_7b/mlvu/result.json ng_mlvu_frame \
  || wait_for eval/exp/nullgran_mlvu_frame_q25_2026-07-29/qwenvl25_7b/mlvu/result.json ng_mlvu_frame

bash ablation/scripts/run_gate_ablation.sh mlvu none 2,3 29921
sleep 60
wait_for "eval/exp/gateabl_mlvu_none_q25_$(date +%Y-%m-%d)/qwenvl25_7b/mlvu/result.json" ga_mlvu_none

bash ablation/scripts/run_null_granularity.sh mlvu compose 2,3 29922
echo "$(date +%T) MLVU ladder queue dispatched"
