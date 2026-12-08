#!/usr/bin/env bash
# Install re-fetched LongVideoBench videos over the corrupt local copies, then answer their rows.
#
# Replaces a file ONLY when the fetched copy decodes and carries at least 95% of the duration the
# benchmark declares for it -- the corrupt local copies fail exactly that test (one holds 55s of a
# 3468s video). The displaced file is kept alongside as .corrupt so nothing is destroyed.
#
# Installing is all this does by default. The 16 recovered rows are deliberately NOT answered on their
# own: they would be decoded under a newer decode rule than the published 1321, so a stitched pool
# would mix two code versions. They are picked up by the next full-pool confirmation deployment, which
# covers all 1337 rows under one configuration.
#
# Set RUN_AFTER=1 to additionally wait for GPUs and answer just those rows (provisional numbers only).
#
# Usage: [RUN_AFTER=1] install_lvb_recovered.sh <staging_dir> [gpu_a,gpu_b] [rdzv_port] [tmux_session_to_wait_for]
set -uo pipefail
cd /share/logic

STAGE="${1:?staging dir}"; GPUS="${2:-}"; PORT="${3:-}"; WAIT_FOR="${4:-}"
RUN_AFTER="${RUN_AFTER:-0}"
VID=data/LongVideoBench/videos

echo "$(date +%T) verifying fetched files in $STAGE"
/share/miniconda3/envs/pe/bin/python - "$STAGE" "$VID" <<'PY'
import json, os, sys, glob
import decord
stage, viddir = sys.argv[1], sys.argv[2]
meta = {it["video_path"].split("/")[-1]: it for it in json.load(open("data/LongVideoBench/lvb_val.json"))}
ok, bad = [], []
for f in sorted(glob.glob(os.path.join(stage, "*.mp4"))):
    base = os.path.basename(f)
    declared = meta.get(base, {}).get("duration")
    try:
        vr = decord.VideoReader(f)
        implied = len(vr) / vr.get_avg_fps()
    except Exception as e:
        bad.append((base, f"decode failed: {type(e).__name__}")); continue
    if declared and implied < 0.95 * declared:
        bad.append((base, f"holds {implied:.0f}s of {declared:.0f}s")); continue
    ok.append((base, implied, declared))
for b, why in bad:
    print(f"  REJECT {b}: {why}")
for b, i, d in ok:
    print(f"  ACCEPT {b}: {i:.0f}s of {d:.0f}s declared")
open(os.path.join(stage, ".accepted"), "w").write("\n".join(b for b, _, _ in ok))
PY

ACCEPTED=$(cat "$STAGE/.accepted" 2>/dev/null)
[ -n "$ACCEPTED" ] || { echo "$(date +%T) nothing passed verification; not touching the dataset"; exit 1; }

for b in $ACCEPTED; do
  if [ -f "$VID/$b" ]; then mv -f "$VID/$b" "$VID/$b.corrupt"; fi
  cp "$STAGE/$b" "$VID/$b"
  echo "$(date +%T) installed $b ($(stat -c%s "$VID/$b") bytes; previous kept as $b.corrupt)"
done

if [ "$RUN_AFTER" != "1" ]; then
  echo "$(date +%T) install complete; not answering the recovered rows (they belong to the next"
  echo "         full-pool confirmation deployment, so all 1337 rows share one configuration)."
  exit 0
fi

if [ -n "$WAIT_FOR" ]; then
  echo "$(date +%T) waiting for tmux session '$WAIT_FOR' to release GPUs ${GPUS}"
  while tmux has-session -t "$WAIT_FOR" 2>/dev/null; do sleep 120; done
  echo "$(date +%T) GPUs free"
fi

bash ablation/scripts/run_lvb_recovered.sh "${GPUS:?gpus}" "${PORT:?port}"
