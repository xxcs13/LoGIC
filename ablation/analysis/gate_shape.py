"""0-GPU audit of what the concept-admission gate actually does on deployed runs.

Reports, per benchmark and per question type: how many concepts are parsed, how many the chance-null
gate keeps and drops, how often a row loses at least one concept, how often EVERY concept is dropped
(the `_select_topk` single-best-qterm fallback), the fed-frame count, and how often the global cap
binds.

The fallback rate and the fed-frame count on fallback rows are the load-bearing numbers: that branch
is a safety net in the code but can be the operating regime for a whole question type, in which case
the module feeds a fraction of its usual budget without any caller being aware of it.

Reads deployed dumps only -- no model, no GPU. Usage: python ablation/analysis/gate_shape.py
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict

GLOBAL_CAP = 96

RUNS = [
    ("VideoMME q2.5 (frame-level reference)",
     "eval/exp/verify_vmme_q25_2026-07-24/qwenvl25_7b/videomme/output.json"),
    ("MLVU q2.5 (concept-level reference)",
     "eval/exp/verify_mlvu_q25_2026-07-24/qwenvl25_7b/mlvu/output.json"),
]


def _rows(path):
    d = json.load(open(path))
    return d.get("output", d) if isinstance(d, dict) else d


def audit(label, path, cap=GLOBAL_CAP):
    fired = [r for r in _rows(path) if r.get("pe_diag")]
    if not fired:
        print(f"\n=== {label} === gate never fired")
        return
    n = len(fired)
    kept_hist = Counter()
    per_type = defaultdict(lambda: [0, 0, 0, 0, 0, 0.0])  # rows, sumM, sumKept, sumDrop, fallback, sumFrames
    frames, capbind, fallback = [], 0, 0
    for r in fired:
        d = r["pe_diag"]
        kept, dropped = d.get("kept") or [], d.get("dropped") or []
        nf = d.get("n_frames") or 0
        frames.append(nf)
        kept_hist[len(kept)] += 1
        capbind += nf >= cap
        # every concept failed the null -> the fallback rescued exactly one sub-query
        fb = len(kept) == 1 and len(dropped) >= 1
        fallback += fb
        a = per_type[r.get("task_type") or "?"]
        a[0] += 1; a[1] += len(kept) + len(dropped); a[2] += len(kept)
        a[3] += len(dropped); a[4] += fb; a[5] += nf

    print(f"\n=== {label} — gate fired on {n} rows ===")
    print(f"|kept| histogram: {dict(sorted(kept_hist.items()))}")
    print(f"fed frames: mean {sum(frames)/n:.1f}  min {min(frames)}  max {max(frames)}"
          f"   cap({cap}) binds on {100*capbind/n:.1f}% of rows")
    print(f"all-dropped fallback: {fallback}/{n} = {100*fallback/n:.1f}% of fired rows")
    hdr = f"{'type':<18}{'rows':>6}{'M':>7}{'kept':>7}{'drop':>7}{'rows w/drop':>13}{'fallback':>10}{'frames':>9}"
    print(hdr)
    for t, a in sorted(per_type.items(), key=lambda kv: -kv[1][0]):
        rows = a[0]
        with_drop = sum(1 for r in fired
                        if (r.get("task_type") or "?") == t and (r["pe_diag"].get("dropped") or []))
        print(f"{t:<18}{rows:>6}{a[1]/rows:>7.2f}{a[2]/rows:>7.2f}{a[3]/rows:>7.2f}"
              f"{100*with_drop/rows:>12.1f}%{100*a[4]/rows:>9.1f}%{a[5]/rows:>9.1f}")


if __name__ == "__main__":
    for label, path in RUNS:
        try:
            audit(label, path)
        except FileNotFoundError:
            print(f"\n=== {label} === missing dump: {path}")
