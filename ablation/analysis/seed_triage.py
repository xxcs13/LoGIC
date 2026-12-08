"""0-GPU triage: is the retrieval chance reference robust to the isotropic-null random seed?

`chance_sharpness` (utils/pe_rag/retrieve.py) estimates the per-video chance-level peak-sharpness from
64 isotropic random text directions drawn with a fixed seed (default 0). A reviewer asks whether the
deployed numbers would change under a different seed. Answering that on the real benchmarks costs six
GPU deployments (2 flags x 3 seeds); this script is the cheap first look that decides whether those runs
are needed at all.

Two questions, seeds {0, 1, 2}, read from deployed dumps only (no model call needed for part 1, one
frozen PE-Core text forward per sampled row for part 2):

1. tau stability -- over up to 120 gate-fired videos per benchmark (deduplicated video_name from rows
   with non-null pe_diag in eval/exp/final_{videomme,mlvu,lvb}_q25_2026-07-30/*/*/output.json;
   embeddings via torch.load on graphs/pe_index/PE-Core-L14-336/<video_stem>.pt, cpu), compute
   chance_sharpness at k=16 per seed and report the median relative deviation of seeds 1, 2 from seed 0.

2. selection stability -- over up to 60 gate-fired rows per benchmark, build a cross-modal sims matrix
   with the row's own answer candidates as sub-queries (embed_text(..., device="cpu")). This proxy omits
   the router's keywords: those come from a VLM forward and are not recoverable offline. Run the
   deployed selection core (_select_topk) with tau recomputed per seed (frame_null=True for VideoMME and
   LVB, False for MLVU -- the deployed --logic config, utils/config.py) and report the median Jaccard of
   the fed frame set between seed 0 and seed 1, and between seed 0 and seed 2, plus the mean relative
   shift in fed-frame count for each pair.

PRE-REGISTERED (written before the numbers were seen): offline verdict PASS if median Jaccard >= 0.95
AND |mean fed-count shift| <= 2% on every benchmark -- seed robustness is then established at the
selection level and a supplementary sentence suffices; BORDERLINE if any benchmark falls in
[0.90, 0.95) -- author decision; FAIL below 0.90 -- the six GPU runs are needed. Applied per benchmark
as: worst (minimum) of the two seed-pair Jaccard medians against the band, worst (maximum absolute) of
the two seed-pair mean fed-count shifts against 2%.

Usage: /share/miniconda3/envs/pe/bin/python ablation/analysis/seed_triage.py
"""
from __future__ import annotations

import json
import os
import random
import sys

os.environ.setdefault("PE_TEXT_ONLY", "1")
import torch

torch.set_num_threads(2)
sys.path.insert(0, "/share/logic")
os.chdir("/share/logic")

from utils.pe_rag.encoder import embed_text
from utils.pe_rag.retrieve import _select_topk, chance_sharpness

CACHE = "graphs/pe_index/PE-Core-L14-336"
K, CAP = 16, 96
SEEDS = (0, 1, 2)
TAU_N, SEL_N = 120, 60
SAMPLE_RNG_SEED = 12345          # fixed seed for WHICH videos/rows are sampled; unrelated to SEEDS

RUNS = [
    ("VideoMME", "eval/exp/final_videomme_q25_2026-07-30/qwenvl25_7b/videomme/output.json", True),
    ("MLVU", "eval/exp/final_mlvu_q25_2026-07-30/qwenvl25_7b/mlvu/output.json", False),
    ("LVB", "eval/exp/final_lvb_q25_2026-07-30/qwenvl25_7b/lvb/output.json", True),
]


def _fired_rows(path):
    d = json.load(open(path))
    rows = d.get("output", d) if isinstance(d, dict) else d
    return [r for r in rows if r.get("pe_diag")]


def _stem(video_name):
    return str(video_name).rsplit(".", 1)[0]


def _load_emb(video_name):
    p = os.path.join(CACHE, f"{_stem(video_name)}.pt")
    if not os.path.exists(p):
        return None
    d = torch.load(p, map_location="cpu")
    return d["emb"].float(), d["idx"]


def tau_stability(label, rows, rng):
    """Median relative deviation of chance_sharpness(seed=1|2) from chance_sharpness(seed=0),
    over up to TAU_N distinct gate-fired videos -- no text embedding needed, frame geometry only."""
    videos = sorted({r["video_name"] for r in rows})
    sample = videos if len(videos) <= TAU_N else rng.sample(videos, TAU_N)
    dev1, dev2, used = [], [], 0
    for v in sample:
        loaded = _load_emb(v)
        if loaded is None:
            continue
        emb, _ = loaded
        if emb.shape[0] < K:
            continue
        tau0 = chance_sharpness(emb, K, seed=0)
        tau1 = chance_sharpness(emb, K, seed=1)
        tau2 = chance_sharpness(emb, K, seed=2)
        if tau0 == 0:
            continue
        dev1.append(abs(tau1 - tau0) / abs(tau0))
        dev2.append(abs(tau2 - tau0) / abs(tau0))
        used += 1
    if not used:
        print(f"\n=== {label} tau stability === no usable videos")
        return None
    med1 = sorted(dev1)[len(dev1) // 2]
    med2 = sorted(dev2)[len(dev2) // 2]
    print(f"\n=== {label} tau stability -- {used} videos ===")
    print(f"  median relative deviation, seed 1 vs seed 0: {100*med1:.3f}%")
    print(f"  median relative deviation, seed 2 vs seed 0: {100*med2:.3f}%")
    return {"n": used, "med_dev_1": med1, "med_dev_2": med2}


def selection_stability(label, rows, frame_null, rng):
    """Median Jaccard of the fed frame set and mean relative fed-count shift, seed 0 vs 1 and 0 vs 2,
    over up to SEL_N gate-fired rows. Sub-queries = the row's own answer candidates (proxy; the
    deployed router keywords are a VLM output and are not recoverable offline)."""
    sample = rows if len(rows) <= SEL_N else rng.sample(rows, SEL_N)
    jac1, jac2, shift1, shift2, used = [], [], [], [], 0
    for r in sample:
        loaded = _load_emb(r["video_name"])
        if loaded is None:
            continue
        emb, fidx = loaded
        if emb.shape[0] < K:
            continue
        cands = [c.strip() for c in r["candidates"]]
        if len(cands) < 2:
            continue
        temb = embed_text(cands, device="cpu")
        sims = emb @ temb.T
        fed = {}
        for seed in SEEDS:
            tau = chance_sharpness(emb, K, seed=seed)
            sel, _ = _select_topk(sims, fidx, K, CAP, True, tau, frame_null=frame_null)
            fed[seed] = set(sel)
        if not fed[0]:
            continue
        for seed, jac_list, shift_list in ((1, jac1, shift1), (2, jac2, shift2)):
            a, b = fed[0], fed[seed]
            jac_list.append(len(a & b) / len(a | b) if (a | b) else 1.0)
            shift_list.append((len(b) - len(a)) / len(a))
        used += 1
    if not used:
        print(f"\n=== {label} selection stability === no usable rows")
        return None
    med_jac1 = sorted(jac1)[len(jac1) // 2]
    med_jac2 = sorted(jac2)[len(jac2) // 2]
    mean_shift1 = 100 * sum(shift1) / used
    mean_shift2 = 100 * sum(shift2) / used
    print(f"\n=== {label} selection stability -- {used} rows (frame_null={frame_null}) ===")
    print(f"  median Jaccard, seed 0 vs 1: {med_jac1:.3f}   mean fed-count shift: {mean_shift1:+.2f}%")
    print(f"  median Jaccard, seed 0 vs 2: {med_jac2:.3f}   mean fed-count shift: {mean_shift2:+.2f}%")
    return {"n": used, "med_jac_1": med_jac1, "med_jac_2": med_jac2,
            "mean_shift_1": mean_shift1, "mean_shift_2": mean_shift2}


def verdict(sel_stats):
    jac_min = min(sel_stats["med_jac_1"], sel_stats["med_jac_2"])
    shift_max_abs = max(abs(sel_stats["mean_shift_1"]), abs(sel_stats["mean_shift_2"]))
    if jac_min >= 0.95 and shift_max_abs <= 2.0:
        return "PASS", jac_min, shift_max_abs
    if jac_min < 0.90:
        return "FAIL", jac_min, shift_max_abs
    if 0.90 <= jac_min < 0.95:
        return "BORDERLINE", jac_min, shift_max_abs
    return "BORDERLINE (fed-count shift exceeds pre-registered bound)", jac_min, shift_max_abs


def main():
    for label, path, frame_null in RUNS:
        rows = _fired_rows(path)
        if not rows:
            print(f"\n=== {label} === gate never fired")
            continue
        rng = random.Random(SAMPLE_RNG_SEED)
        tau_stability(label, rows, rng)
        rng = random.Random(SAMPLE_RNG_SEED)
        sel_stats = selection_stability(label, rows, frame_null, rng)
        if sel_stats is None:
            continue
        v, jac_min, shift_max_abs = verdict(sel_stats)
        print(f"  pre-registered verdict ({label}): {v}"
              f"  [worst median Jaccard {jac_min:.3f}, worst |mean fed-count shift| {shift_max_abs:.2f}%]")


if __name__ == "__main__":
    main()
