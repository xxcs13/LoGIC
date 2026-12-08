#!/bin/bash
# Waits for the running n_dirs pilot's LLaVA-Video queue to finish (single 4-GPU node, no parallelism
# possible), then runs the "center, no filter" (--pe_gate_ablate none --pe_col_calib) matrix for all
# three hosts, sequentially.
LLAVA_NDIRS_LOG=/share/mosaic/eval/exp/nulldirs_pilot_llava_2026-09-06/queue.log
until grep -q "^ALL-DONE" "$LLAVA_NDIRS_LOG" 2>/dev/null; do sleep 30; done
echo "n_dirs pilot finished -- starting colcal-noneraw q25 queue $(date -u +%FT%TZ)"
bash /share/mosaic/eval/exp/colcenter_noneraw_2026-09-07/driver_q25.sh
echo "colcal-noneraw q25 finished -- starting q2vl queue $(date -u +%FT%TZ)"
bash /share/mosaic/eval/exp/colcenter_noneraw_2026-09-07/driver_q2vl.sh
echo "colcal-noneraw q2vl finished -- starting llava queue $(date -u +%FT%TZ)"
bash /share/mosaic/eval/exp/colcenter_noneraw_2026-09-07/driver_llava.sh
echo "CHAIN-ALL-DONE $(date -u +%FT%TZ)"
