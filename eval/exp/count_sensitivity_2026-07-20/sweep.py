"""0-GPU robustness sweep on the MLVU recurrence-count operator (utils/recur_count/segment.py).

Purpose: ROBUSTNESS analysis for the paper appendix -- is the deployed count operator sitting on a
flat region of each structural-choice axis, or a cliff? The deployed constants stay as-is; nothing
here is an adoption/tuning recommendation.

Deployed operator (utils.recur_count.segment.scene_run_count / _scene_relevance_runs):
  - scenes = PE change-point segmentation, cut count k = #{adjacent-cosine drops < median - 1.0*std},
    capped at max_scenes-1.
  - per-scene relevance = cosine(scene-mean-embedding, event-text-embedding).
  - detection null = chance_sharpness(S, k=1, n_dirs=64, seed=0) (utils/pe_rag/retrieve.py, isotropic
    random-direction chance floor), scene detected iff (rel - rel.mean()) > tau.
  - count at granularity g = # of contiguous detected runs.
  - g swept from 3 to gmax = max(4, min(natural, 60)), natural = #{adjacent-cosine drops < median-std}
    (the video's own change-point count); final count = MODE over the sweep.
  - mapped to nearest numeric MC option (count_to_letter); fires only on recurrence-count questions
    with numeric options, else falls back to pred_holistic.

CPU-only. Read-only on module code and dumps; writes only inside this directory. Reuses deployed
functions (is_recurrence_count, event_phrase, count_to_letter, chance_sharpness, embed_text,
video_frame_embeddings) unmodified; only scene_bounds_from_emb / _scene_relevance_runs / scene_run_count
are copied here with their constants exposed as parameters (monkeypatch-by-copy, no module edits),
following the eval/exp/p4bc_falsifiers_2026-07-20/p4c_persistence.py calibration pattern.

Axes (one structural choice at a time, all others at deployed value):
  1. g_start (sweep floor)              in {2, 3*, 4, 5}
  2. change-point threshold c (median - c*std) in {0.5, 0.75, 1.0*, 1.25, 1.5}
  3. n_dirs (isotropic null directions)  in {16, 32, 64*, 128, 256}
  4. seed (null direction seed, n_dirs=64) in {0*, 1, 2, 3, 4}
  5. compute cap                         in {40, 60*, 80, None (no cap)}
(* = deployed value)
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""           # CPU-only hard guard (before torch import)
os.environ.setdefault("PE_TEXT_ONLY", "1")        # drop PE vision tower; frame embeds come from cache

import json
import sys
import time
from collections import Counter

import torch
torch.set_num_threads(8)

sys.path.insert(0, "/share/LoGIC")

# ---- deployed module code (reused, not re-implemented) ----
from utils.recur_count import is_recurrence_count, event_phrase, numeric_options, count_to_letter
from utils.recur_count.segment import scene_run_count as deployed_scene_run_count
from utils.pe_rag.index import video_frame_embeddings
from utils.pe_rag.encoder import embed_text
from utils.pe_rag.retrieve import chance_sharpness

DUMP = "/share/LoGIC/eval/exp/mlvu_own_baseline_2026-07-17/qwenvl25_7b/mlvu/output.json"
MODEL_ID = "PE-Core-L14-336"
STRIDE = 2
OUT_DIR = "/share/LoGIC/eval/exp/count_sensitivity_2026-07-20"

# deployed values
D_GSTART, D_C, D_NDIRS, D_SEED, D_CAP = 3, 1.0, 64, 0, 60


def load_count_rows():
    d = json.load(open(DUMP))
    seen, rows = set(), []
    for r in d:                                   # dedup (video_name, question) keep-first -> 2170 total
        k = (r["video_name"], r["question"])
        if k in seen:
            continue
        seen.add(k)
        rows.append(r)
    return [r for r in rows if r["task_type"] == "count"]


# ---------------------------------------------------------------------------
# Parametrized copies of segment.py's scene_bounds_from_emb / _scene_relevance_runs / scene_run_count,
# each deployed constant exposed as an argument. Structurally identical to the deployed code; reduces
# to it exactly at (g_start=3, c=1.0, n_dirs=64, seed=0, cap=60). Module files are NOT edited.
# ---------------------------------------------------------------------------

def scene_bounds_param(emb, idx, max_scenes, c):
    E = emb / (emb.norm(dim=-1, keepdim=True) + 1e-6)
    adj = (E[:-1] * E[1:]).sum(-1)
    n = len(idx)
    il = idx.tolist() if hasattr(idx, "tolist") else list(idx)
    if n <= 2:
        return [(int(il[0]), int(il[-1]) + 1)]
    k = min(max_scenes - 1, max(1, int((adj < adj.median() - c * adj.std()).sum())))
    cut = set(int(i) for i in torch.topk(-adj, k).indices.tolist())
    bounds, start = [], 0
    for i in range(n - 1):
        if i in cut:
            bounds.append((int(il[start]), int(il[i + 1]))); start = i + 1
    bounds.append((int(il[start]), int(il[-1]) + 1))
    return [b for b in bounds if b[1] > b[0]]


def scene_relevance_runs_param(emb, idx, event_emb, max_scenes, c, n_dirs, seed):
    E = emb / (emb.norm(dim=-1, keepdim=True) + 1e-6)
    idx_list = idx.tolist() if hasattr(idx, "tolist") else list(idx)
    pos = {int(v): i for i, v in enumerate(idx_list)}
    sc = []
    for lo, hi in scene_bounds_param(emb, idx, max_scenes, c):
        rows = [pos[v] for v in range(lo, hi) if v in pos] or [0]
        m = E[rows].mean(0)
        sc.append(m / (m.norm() + 1e-8))
    S = torch.stack(sc)
    rel = (S @ event_emb).float().numpy()
    tau = chance_sharpness(S, k=1, n_dirs=n_dirs, seed=seed)
    det = (rel - rel.mean()) > tau
    import numpy as np
    return int(np.sum(det[1:] & ~det[:-1]) + (1 if len(det) and det[0] else 0))


def scene_run_count_param(emb, idx, event_emb, g_start=D_GSTART, c=D_C, n_dirs=D_NDIRS, seed=D_SEED, cap=D_CAP):
    """Generalization of the deployed sweep-and-mode. Deployed floor 'max(4, min(natural,60))' with
    g_start=3 is the g_start=3 case of 'max(g_start+1, min(natural,cap))' (guarantees >=2 sweep points);
    'cap=None' means no compute cap (gmax = max(g_start+1, natural))."""
    E = emb / (emb.norm(dim=-1, keepdim=True) + 1e-6)
    adj = (E[:-1] * E[1:]).sum(-1)
    natural = int((adj < adj.median() - c * adj.std()).sum())
    gmax = max(g_start + 1, natural if cap is None else min(natural, cap))
    counts = [scene_relevance_runs_param(emb, idx, event_emb, g, c, n_dirs, seed) for g in range(g_start, gmax + 1)]
    return Counter(counts).most_common(1)[0][0], natural


# ---------------------------------------------------------------------------

_EMB_CACHE = {}


def get_emb_idx(video_name):
    if video_name not in _EMB_CACHE:
        emb, idx = video_frame_embeddings(video_name, None, stride=STRIDE, model_id=MODEL_ID)
        _EMB_CACHE[video_name] = (emb.float(), idx)
    return _EMB_CACHE[video_name]


def build_row_meta(rows):
    """Precompute fires / event_emb / gold / dump_pred / pred_holistic / candidates once (shared by
    every axis+setting)."""
    meta = []
    for r in rows:
        fires = is_recurrence_count(r["question"], router="extended") and bool(numeric_options(r["candidates"]))
        ep = event_phrase(r["question"])
        event_emb = embed_text([ep], model_id=MODEL_ID, device="cpu")[0] if fires else None
        meta.append(dict(
            video=r["video_name"], fires=fires, event_emb=event_emb,
            gold=r["answer"], dump_pred=r["pred"], pred_holistic=r["pred_holistic"],
            candidates=r["candidates"],
        ))
    return meta


def cell_accuracy(meta, g_start, c, n_dirs, seed, cap):
    """Count-cell accuracy (x/206) for one setting: deployed operator reconstruction (mode-count ->
    nearest option if fires, else pred_holistic), scored against gold. Also returns per-row natural
    (for the compute-cap 'how many videos affected' diagnostic)."""
    correct = 0
    naturals = []
    for m in meta:
        if not m["fires"]:
            correct += (m["pred_holistic"] == m["gold"])
            naturals.append(None)
            continue
        emb, idx = get_emb_idx(m["video"])
        count, natural = scene_run_count_param(emb, idx, m["event_emb"], g_start, c, n_dirs, seed, cap)
        letter = count_to_letter(count, m["candidates"])
        pred = letter if letter is not None else m["pred_holistic"]
        correct += (pred == m["gold"])
        naturals.append(natural)
    return correct, naturals


def calibrate(meta):
    """Step 1: at deployed values, reproduce the deployed 166/206 cell EXACTLY, using both (a) this
    script's parametrized functions at deployed settings and (b) the untouched deployed
    scene_run_count, to confirm the parametrization is faithful."""
    correct_param = 0
    correct_deployed = 0
    mismatches = []
    for m in meta:
        if not m["fires"]:
            ok = (m["pred_holistic"] == m["gold"])
            correct_param += ok
            correct_deployed += ok
            continue
        emb, idx = get_emb_idx(m["video"])
        count_p, _ = scene_run_count_param(emb, idx, m["event_emb"], D_GSTART, D_C, D_NDIRS, D_SEED, D_CAP)
        letter_p = count_to_letter(count_p, m["candidates"])
        pred_p = letter_p if letter_p is not None else m["pred_holistic"]
        correct_param += (pred_p == m["gold"])

        count_d = deployed_scene_run_count(m["video"], None, m["event_emb"], stride=STRIDE, model_id=MODEL_ID)
        letter_d = count_to_letter(count_d, m["candidates"])
        pred_d = letter_d if letter_d is not None else m["pred_holistic"]
        correct_deployed += (pred_d == m["gold"])
        if count_p != count_d:
            mismatches.append((m["video"], count_p, count_d))
    return correct_param, correct_deployed, mismatches


def main():
    t0 = time.time()
    rows = load_count_rows()
    print(f"[load] count rows (deduped): {len(rows)}", file=sys.stderr)
    meta = build_row_meta(rows)
    n_fires = sum(1 for m in meta if m["fires"])
    print(f"[load] fires={n_fires}/{len(meta)}", file=sys.stderr)

    t_cal = time.time()
    cal_param, cal_deployed, mism = calibrate(meta)
    print(f"[calibration] param={cal_param}/206  deployed={cal_deployed}/206  "
          f"mismatched_counts={len(mism)}  ({time.time()-t_cal:.1f}s)", file=sys.stderr)
    if cal_deployed != 166 or cal_param != 166 or mism:
        print("[calibration] FAILED to reproduce deployed 166/206 exactly. Stopping.", file=sys.stderr)
        for x in mism[:10]:
            print(f"  mismatch: {x}", file=sys.stderr)
        json.dump(dict(cal_param=cal_param, cal_deployed=cal_deployed, mismatches=mism),
                   open(os.path.join(OUT_DIR, "calibration_FAILED.json"), "w"), indent=2)
        sys.exit(1)

    axes = {}

    # 1. sweep floor g_start
    t = time.time()
    axes["g_start"] = {}
    for v in [2, 3, 4, 5]:
        correct, _ = cell_accuracy(meta, v, D_C, D_NDIRS, D_SEED, D_CAP)
        axes["g_start"][v] = correct
    print(f"[axis 1: g_start] {axes['g_start']}  ({time.time()-t:.1f}s)", file=sys.stderr)

    # 2. change-point threshold c
    t = time.time()
    axes["threshold_c"] = {}
    for v in [0.5, 0.75, 1.0, 1.25, 1.5]:
        correct, _ = cell_accuracy(meta, D_GSTART, v, D_NDIRS, D_SEED, D_CAP)
        axes["threshold_c"][v] = correct
    print(f"[axis 2: threshold_c] {axes['threshold_c']}  ({time.time()-t:.1f}s)", file=sys.stderr)

    # 3. n_dirs
    t = time.time()
    axes["n_dirs"] = {}
    for v in [16, 32, 64, 128, 256]:
        correct, _ = cell_accuracy(meta, D_GSTART, D_C, v, D_SEED, D_CAP)
        axes["n_dirs"][v] = correct
    print(f"[axis 3: n_dirs] {axes['n_dirs']}  ({time.time()-t:.1f}s)", file=sys.stderr)

    # 4. seed (n_dirs=64 fixed)
    t = time.time()
    axes["seed"] = {}
    for v in [0, 1, 2, 3, 4]:
        correct, _ = cell_accuracy(meta, D_GSTART, D_C, D_NDIRS, v, D_CAP)
        axes["seed"][v] = correct
    print(f"[axis 4: seed] {axes['seed']}  ({time.time()-t:.1f}s)", file=sys.stderr)

    # 5. compute cap
    t = time.time()
    axes["cap"] = {}
    cap_affected = {}
    for v in [40, 60, 80, None]:
        correct, naturals = cell_accuracy(meta, D_GSTART, D_C, D_NDIRS, D_SEED, v)
        axes["cap"][str(v)] = correct
        n_affected = sum(1 for x in naturals if x is not None and v is not None and x > v)
        cap_affected[str(v)] = n_affected
    print(f"[axis 5: cap] {axes['cap']}  affected={cap_affected}  ({time.time()-t:.1f}s)", file=sys.stderr)

    wall = time.time() - t0
    out = dict(
        n=len(meta), n_fires=n_fires,
        calibration=dict(param=cal_param, deployed=cal_deployed, mismatches=len(mism)),
        axes=axes, cap_affected=cap_affected,
        wall_clock_sec=wall,
    )
    json.dump(out, open(os.path.join(OUT_DIR, "results.json"), "w"), indent=2)
    print(f"\n[done] total wall clock: {wall:.1f}s. wrote {OUT_DIR}/results.json", file=sys.stderr)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
