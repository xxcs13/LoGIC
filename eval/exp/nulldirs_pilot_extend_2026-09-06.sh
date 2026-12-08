#!/bin/bash
# Chains the Qwen2-VL and LLaVA-Video n_dirs pilots after the running Qwen2.5-VL queue
# (nulldirs_pilot_q25_2026-09-06) finishes, so all three hosts share the single 4-GPU node
# without contending for it.
Q25_LOG=/share/mosaic/eval/exp/nulldirs_pilot_q25_2026-09-06/queue.log
until grep -q "^ALL-DONE" "$Q25_LOG" 2>/dev/null; do sleep 30; done
echo "q25 queue finished -- starting q2vl queue $(date -u +%FT%TZ)"
bash /share/mosaic/eval/exp/nulldirs_pilot_q2vl_2026-09-06/driver.sh
echo "q2vl queue finished -- starting llava queue $(date -u +%FT%TZ)"
bash /share/mosaic/eval/exp/nulldirs_pilot_llava_2026-09-06/driver.sh
echo "EXTEND-ALL-DONE $(date -u +%FT%TZ)"
