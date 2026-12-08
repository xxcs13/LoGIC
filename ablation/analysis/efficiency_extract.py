"""Representative efficiency comparison, extracted from existing logs and dumps (no re-run).

Wall time comes from the largest tqdm elapsed stamp in the run's own log; the rank count from the
distinct rank ids in the same log; frame statistics from the prediction dump. Values the artifacts do
not record (peak memory, PE index build cost) are reported as not recorded rather than estimated.
The forward counts per question are structural facts of the pipeline: one visual answering forward in
every configuration; the augmented path adds one text-only prior forward per question (the decode
contrast) and one text-only decompose forward on the rows retrieval routes.

Usage: python ablation/analysis/efficiency_extract.py [cap450_run_dir] [ours_run_dir]
"""
from __future__ import annotations

import json
import re
import sys
import glob
import os

DEFAULTS = [
    ("Cap-450", "eval/exp/lad_videomme_uniform_q25_2026-07-31"),
    ("Ours", "eval/exp/final_videomme_q25_2026-07-30"),
]


def wall_and_ranks(run_dir):
    log = os.path.join(run_dir, "run.log")
    txt = open(log, errors="replace").read()
    stamps = re.findall(r"\[(\d+):(\d{2}):(\d{2})<", txt)
    secs = max((int(h) * 3600 + int(m) * 60 + int(s) for h, m, s in stamps), default=0)
    ranks = len(set(re.findall(r"Rank (\d+) Processing", txt)))
    return secs, ranks


def frame_stats(run_dir):
    out = glob.glob(os.path.join(run_dir, "*", "*", "output.json"))[0]
    d = json.load(open(out))
    rows = d.get("output", d) if isinstance(d, dict) else d
    gated = [r["pe_diag"]["n_frames"] for r in rows if r.get("pe_diag")]
    n = len(rows)
    return n, len(gated), (sum(gated) / len(gated) if gated else None)


def main(cap450=DEFAULTS[0][1], ours=DEFAULTS[1][1]):
    print(f"{'':<22}{'Cap-450':>14}{'Ours':>14}")
    rows = {}
    for name, d in (("Cap-450", cap450), ("Ours", ours)):
        secs, ranks = wall_and_ranks(d)
        n, g, mean_f = frame_stats(d)
        rows[name] = dict(secs=secs, ranks=ranks, n=n, g=g, mean_f=mean_f, dir=d)
    a, b = rows["Cap-450"], rows["Ours"]
    print(f"{'run':<22}{os.path.basename(a['dir']):>14}{os.path.basename(b['dir'])[:14]:>14}")
    print(f"{'questions':<22}{a['n']:>14}{b['n']:>14}")
    print(f"{'wall time':<22}{a['secs']//3600}h{(a['secs']%3600)//60:02d}m{'':>7}"
          f"{b['secs']//3600}h{(b['secs']%3600)//60:02d}m")
    print(f"{'GPUs (ranks)':<22}{a['ranks']:>14}{b['ranks']:>14}")
    print(f"{'GPU-hours':<22}{a['secs']*a['ranks']/3600:>14.2f}{b['secs']*b['ranks']/3600:>14.2f}")
    print(f"{'frames, routed rows':<22}{'min(450,N)':>14}{b['mean_f']:>14.1f}")
    print(f"{'routed rows':<22}{'-':>14}{f'{b[chr(103)]}/{b[chr(110)]}':>14}")
    print(f"{'frames, other rows':<22}{'min(450,N)':>14}{'min(450,N)':>14}")
    print(f"{'visual forwards / q':<22}{1:>14}{1:>14}")
    print(f"{'text-only forwards / q':<22}{0:>14}{'1 + routed':>14}")
    print("\nnot recorded in these artifacts: peak GPU memory; PE frame-index build cost (the runs")
    print("read a prebuilt cache). The pipeline is video-decode-bound, so wall time tracks decoding,")
    print("not the fed frame count.")


if __name__ == "__main__":
    main(*sys.argv[1:3])
