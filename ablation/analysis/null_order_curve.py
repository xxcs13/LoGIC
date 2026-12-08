"""0-GPU: the chance-null's ORDER-STATISTIC curve, and what the three admission rules read off it.

`chance_sharpness(emb, k)` averages the top-k prominences of 64 random unit directions into ONE
scalar. That scalar is the mean of a curve the same computation already produces and then discards:

    tau(r) = E_random_direction[ r-th largest prominence over this video's frames ],  r = 1..k

The three admission rules differ only in which point of that curve they compare a frame against:

    deployed frame test (--pe_frame_null)  every rank r  vs  mean(tau(1..k))
    --pe_null_adaptive                     every rank r  vs  tau(1)
    per-rank rule (proposed)               rank r        vs  tau(r)

So the curve's SHAPE decides whether the three rules can differ at all. This script measures it.
Frame embeddings alone determine tau; no sub-query text and no VLM forward are needed, so this runs
on CPU from the cached PE index.

PRE-REGISTERED (written before the numbers were seen):
  ratio = tau(1) / mean(tau(1..k)), the factor by which --pe_null_adaptive's floor exceeds the
  deployed floor, measured as the median over sampled videos.
    ratio < 1.10  -> the three rules read nearly the same floor; a per-rank rule is a marginal
                     reshaping and is unlikely to change selection. DEPRIORITIZE.
    ratio > 1.25  -> the floors differ materially; this explains --pe_null_adaptive's measured -20%
                     fed-frame drop, and a per-rank floor is a genuine reshaping. BUILD.
    otherwise     -> inconclusive from the null side; measure the observed side before deciding.

Usage: python ablation/analysis/null_order_curve.py [n_videos_per_benchmark]
"""
from __future__ import annotations

import json
import os
import sys

import torch

torch.set_num_threads(2)  # deployment runs are CPU-decode-bound; stay out of their way

CACHE = "graphs/pe_index/PE-Core-L14-336"
K = 16
N_DIRS = 64
SEED = 0

DUMPS = [
    ("VideoMME", "eval/exp/verify_vmme_q25_2026-07-24/qwenvl25_7b/videomme/output.json"),
    ("MLVU", "eval/exp/verify_mlvu_q25_2026-07-24/qwenvl25_7b/mlvu/output.json"),
]


def null_curve(emb, k=K, n_dirs=N_DIRS, seed=SEED):
    """tau(1..k): mean over random unit directions of each of the top-k prominences.

    Identical draws to retrieve.chance_sharpness, so tau.mean() reproduces that scalar exactly."""
    g = torch.Generator().manual_seed(seed)
    u = torch.randn(emb.shape[1], n_dirs, generator=g)
    u = u / u.norm(dim=0, keepdim=True)
    c = emb.float() @ u                                   # [N frames, n_dirs]
    k = min(max(1, int(k)), c.shape[0])
    prom = torch.topk(c, k, dim=0).values - c.mean(0, keepdim=True)   # [k, n_dirs]
    return prom.mean(1)                                   # [k], descending


def video_names(path, limit):
    d = json.load(open(path))
    rows = d.get("output", d) if isinstance(d, dict) else d
    seen, out = set(), []
    for r in rows:
        if not r.get("pe_diag"):
            continue                                       # only videos the gate actually ran on
        v = r.get("video_name")
        if v and v not in seen:
            seen.add(v); out.append(v)
        if len(out) >= limit:
            break
    return out


def main(per_bench=120):
    for label, dump in DUMPS:
        try:
            names = video_names(dump, per_bench)
        except FileNotFoundError:
            print(f"\n=== {label} === missing dump {dump}"); continue
        curves, ratios, spans = [], [], []
        for v in names:
            p = os.path.join(CACHE, f"{os.path.splitext(v)[0]}.pt")
            if not os.path.exists(p):
                continue
            emb = torch.load(p, map_location="cpu")["emb"]
            if emb.shape[0] < K:
                continue
            t = null_curve(emb)
            curves.append(t)
            ratios.append(float(t[0] / t.mean()))
            spans.append(float(t[0] / t[-1]))
        if not curves:
            print(f"\n=== {label} === no cached videos matched"); continue
        T = torch.stack(curves)
        med = T.median(0).values
        r = torch.tensor(ratios).median().item()
        s = torch.tensor(spans).median().item()
        print(f"\n=== {label} — {len(curves)} videos ===")
        print("median tau(r), r=1..16:")
        print("  " + "  ".join(f"{x:.4f}" for x in med.tolist()))
        print(f"  mean(tau) = {med.mean():.4f}   (this is the deployed scalar)")
        print(f"  tau(1)/mean(tau)  median = {r:.3f}   <- the pre-registered statistic")
        print(f"  tau(1)/tau(16)    median = {s:.3f}")
        verdict = ("DEPRIORITIZE" if r < 1.10 else "BUILD" if r > 1.25 else "INCONCLUSIVE")
        print(f"  pre-registered verdict: {verdict}")
        # where does the deployed scalar sit on the curve? = the rank the deployed rule implicitly uses
        cross = int((med > med.mean()).sum())
        print(f"  deployed floor sits between rank {cross} and {cross+1} of the null curve")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 120)
