"""M1b (0-GPU, descriptive only): do the deployed PE-selected frames form temporally contiguous
clusters or scattered singletons, and how much would a run-based (persistence) selection change the
fed set?

CPU ONLY. Env: conda `pe`, PE_TEXT_ONLY=1, CUDA_VISIBLE_DEVICES="" (set below before `import torch`),
PYTHONPATH=/share/LoGIC. Read-only: loads the already-deployed VideoMME output.json + the prebuilt
graphs/pe_index/PE-Core-L14-336/*.pt frame-embedding cache via utils.pe_rag.FrameGraph.from_video
(the real cache-loading/LRU code path, not a hand-rolled re-implementation); never re-embeds frames,
never touches the GPU, never writes outside this experiment directory.

Rerun of eval/exp/m1b_selection_scatter_2026-07-20/analysis.py after the utils/logic.py ->
utils/mosaic.py (baseline -> Mosaic) rename (commit 73655c3) and flag-surface consolidation (commit
dc73dd3, --pe_null_filter folded into the sharpness_tau=None default). Verified against the current
tree before running: utils/mosaic.py Mosaic.pe_predict qterms construction (lines ~184-192) is
byte-identical to the previous script's build_qterms; utils/pe_rag/retrieve.py's _select_topk /
chance_sharpness signatures are unchanged; the deployed script
(script/4gpu_run_vmme_own_baseline_qwen25vl_rag.sh) passes --enable_pe_retrieve --pe_frame_null
(pe_sharpness_tau defaults to None = chance-null, pe_k_per_term=16, pe_global_cap=96, pe_stride=2,
pe_model=PE-Core-L14-336, no --order_concentrate so order_concentrate_predict never overrides qterms
for this run -- confirmed: override_by is None for 910/912 and 'event_order' for 2/912, i.e.
order_predict's post-hoc override only, not a pe_predict qterms override).

Sampling (seed 0, 150 rows) -- IDENTICAL methodology to the 07-20 script:
  1. pe_diag is not None (PE-routed rows only) -> 912 rows over 304 unique videos, exactly 3
     rows/video (VideoMME asks 3 questions per video) -> 0 duplicate (video_name, question) pairs
     (dedup keep-first is a documented no-op here).
  2. "sample by video hash": key(video) = int(sha256(f"0:{video_name}").hexdigest(), 16); sort the
     304 unique videos ascending by this key; take the first 50 -> all 3 of their PE-routed rows each
     = exactly 150 rows. Deterministic, reproducible, independent of on-disk row order.

Recomputation (calibration): for each sampled row, rebuild qterms EXACTLY as Mosaic.pe_predict
(utils/mosaic.py) does with qterms=None (the only path exercised in this deployed run):
    cands = strip-own-letter-prefix(candidates, letters)
    kw    = info["keywords"] (list; str -> [str]; else [])
    qterms = (kw or [question]) + cands
Frame embeddings come from the disk cache via FrameGraph.from_video(video_name, raw_frames=None,
stride=2, model_id="PE-Core-L14-336") -- raw_frames is never touched on a cache hit with matching
stride (utils/pe_rag/index.py: the raw_video argument is only used to build the index on a cache MISS
or stride mismatch, both of which would be a bug here since this cache was built during the very
deployment run being audited -- passing None makes a silent fallback to re-embedding impossible; any
such path raises and the row is recorded as a cache miss and skipped).
temb = utils.pe_rag.encoder.embed_text(qterms, device="cpu")   # bypass embed_text's default cuda device
tau  = utils.pe_rag.retrieve.chance_sharpness(fg.emb, k_per_term=16)   # per-video chance-null
sims = fg.emb.float() @ temb.T
sel, diag = fg.select_from_sims(sims, k_per_term=16, global_cap=96, weak_filter=True,
                                 sharpness_tau=tau, frame_null=True)
Calibration = diag["kept"], diag["dropped"], diag["n_frames"] compared to the row's logged pe_diag.

Run-based alternative (descriptive; not a design proposal):
  Term universe = the SAME surviving ("kept") terms our recomputation found for the deployed method
  (isolates the run-vs-topk candidate-generation question from any term-survival difference).
  For each surviving term j: mu_j = mean(sims[:, j]) over ALL frames (same mu frame_null uses);
  prominence_i = sims[i, j] - mu_j; above_null_i = prominence_i > tau (k=1 point-wise prominence test
  against the SAME term-level tau -- mirrors sub_null/count's per-unit chance-null primitive).
  Find maximal runs of consecutive (in the stride-sampled grid) above_null frames; keep runs of
  length >= 2 (a "run" = persistence across >=2 consecutive sampled points, not a single spike).
  Candidate pool = union of all frames inside kept runs, over all surviving terms.
  If |pool| > global_cap(96): rank by mean-relevance score_i = mean_j sims[i, j] over the surviving
  terms (mean, not deployed's per-frame MAX -- per the task's explicit "mean-relevance ranking") and
  keep the top 96; else keep the whole pool.
  A surviving term that produces zero qualifying runs contributes nothing (no fallback invented).

Clustering definition (both methods): selected raw-frame indices are drawn from the stride=2 sampled
grid. Two selected frames are "adjacent" iff their raw-index difference equals the stride (i.e. they
are consecutive entries of the embedded grid with nothing sampled in between that could have been
selected). A cluster = a maximal run of pairwise-adjacent selected frames; singleton = cluster size 1.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("PE_TEXT_ONLY", "1")

import hashlib
import json
import sys
import time
from collections import Counter

import torch
torch.set_num_threads(8)

sys.path.insert(0, "/share/LoGIC")
os.chdir("/share/LoGIC")  # FrameGraph.from_video resolves the cache dir relative to cwd

from utils.pe_rag import FrameGraph
from utils.pe_rag.encoder import embed_text
from utils.pe_rag.retrieve import chance_sharpness

OUTPUT_JSON = "/share/LoGIC/eval/exp/videomme_own_baseline_qwen25vl_2026-07-18/qwenvl25_7b/videomme/output.json"
EXP_DIR = "/share/LoGIC/eval/exp/m1b_selection_scatter_2026-07-21"
STRIDE = 2
K_PER_TERM = 16
GLOBAL_CAP = 96
MODEL_ID = "PE-Core-L14-336"
SEED = 0
N_VIDEOS = 50


def build_qterms(row):
    """Mirrors utils/mosaic.py Mosaic.pe_predict qterms=None path exactly."""
    candidates = row["candidates"]
    letters = row.get("letters") or []
    if len(letters) == len(candidates):
        cands = [c[len(L) + 2:].strip() if c.startswith(f"{L}. ") else c.strip()
                 for L, c in zip(letters, candidates)]
    else:
        cands = [c.strip() for c in candidates]
    info = row.get("info") or {}
    kw = info.get("keywords", []) or []
    if isinstance(kw, str):
        kw = [kw]
    elif not isinstance(kw, list):
        kw = []
    kw = [str(k) for k in kw]
    qterms = (kw or [row["question"]]) + cands
    return qterms


def clusters_of(sel_sorted, stride):
    """sel_sorted: ascending raw-frame indices. Returns list of cluster sizes (adjacency = exact
    stride gap, i.e. consecutive entries of the embedded grid)."""
    if not sel_sorted:
        return []
    sizes = []
    cur = 1
    for a, b in zip(sel_sorted, sel_sorted[1:]):
        if b - a == stride:
            cur += 1
        else:
            sizes.append(cur)
            cur = 1
    sizes.append(cur)
    return sizes


def runs_ge2(above_null_bool_by_row_order):
    """above_null_bool_by_row_order: list[bool] in ascending-raw-index row order (embedding-array
    order == frame_idx ascending order, already the case for the cached index).
    Returns list of (start_row, end_row_inclusive) for maximal True-runs of length >= 2."""
    runs = []
    i, n = 0, len(above_null_bool_by_row_order)
    while i < n:
        if above_null_bool_by_row_order[i]:
            j = i
            while j + 1 < n and above_null_bool_by_row_order[j + 1]:
                j += 1
            if j - i + 1 >= 2:
                runs.append((i, j))
            i = j + 1
        else:
            i += 1
    return runs


def run_based_select(sims, frame_idx, kept_terms, tau, global_cap):
    """sims [N,M], frame_idx [N] raw indices ascending. kept_terms: list of surviving term column
    indices (reused from the deployed recomputation). Returns (sel raw-frame indices ascending, info)."""
    candidate_rows = set()
    per_term_runs = {}
    for j in kept_terms:
        col = sims[:, j]
        mu = float(col.mean())
        above = (col - mu > tau).tolist()
        runs = runs_ge2(above)
        per_term_runs[j] = runs
        for s, e in runs:
            candidate_rows.update(range(s, e + 1))
    if not candidate_rows:
        return [], {"n_candidates": 0, "per_term_runs": {j: len(r) for j, r in per_term_runs.items()}}
    rows = sorted(candidate_rows)
    if len(kept_terms) > 0:
        mean_rel = sims[rows][:, kept_terms].mean(dim=1)
    else:
        mean_rel = torch.zeros(len(rows))
    if len(rows) > global_cap:
        order = torch.topk(mean_rel, global_cap).indices.tolist()
        rows = sorted(rows[i] for i in order)
    sel = [int(frame_idx[r]) for r in rows]
    return sel, {"n_candidates": len(candidate_rows), "per_term_runs": {j: len(r) for j, r in per_term_runs.items()}}


def jaccard(a, b):
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / len(sa | sb)


def main():
    t_start = time.time()
    rows = json.load(open(OUTPUT_JSON))
    pe_rows = [r for r in rows if r.get("pe_diag") is not None]

    # dedup keep-first on (video_name, question)
    seen = set()
    deduped = []
    n_dupe_dropped = 0
    for r in pe_rows:
        key = (r["video_name"], r["question"])
        if key in seen:
            n_dupe_dropped += 1
            continue
        seen.add(key)
        deduped.append(r)

    videos = sorted(set(r["video_name"] for r in deduped))

    def vkey(v):
        return int(hashlib.sha256(f"{SEED}:{v}".encode()).hexdigest(), 16)

    videos_sorted = sorted(videos, key=vkey)
    sample_videos = set(videos_sorted[:N_VIDEOS])
    sample_rows = [r for r in deduped if r["video_name"] in sample_videos]

    print(f"[pool] pe_diag non-null rows: {len(pe_rows)}  unique videos: {len(videos)}  "
          f"dupes dropped: {n_dupe_dropped}")
    print(f"[sample] videos: {len(sample_videos)}  rows: {len(sample_rows)}")

    fg_cache = {}
    results = []
    n_cache_miss = 0
    n_calib_match = 0
    n_calib_total = 0

    for i, row in enumerate(sample_rows):
        vname = row["video_name"]
        if vname not in fg_cache:
            try:
                fg = FrameGraph.from_video(vname, None, stride=STRIDE, model_id=MODEL_ID)
                if len(fg) == 0:
                    fg = None
            except Exception as e:
                print(f"  [cache-miss] {vname}: {type(e).__name__}: {e}", flush=True)
                fg = None
            fg_cache[vname] = fg
        fg = fg_cache[vname]
        if fg is None:
            n_cache_miss += 1
            continue

        qterms = build_qterms(row)
        temb = embed_text(qterms, model_id=MODEL_ID, device="cpu")
        frame_emb = fg.emb.float()
        sims = frame_emb @ temb.T
        tau = chance_sharpness(frame_emb, K_PER_TERM)
        sel, diag = fg.select_from_sims(sims, k_per_term=K_PER_TERM, global_cap=GLOBAL_CAP,
                                        weak_filter=True, sharpness_tau=tau, frame_null=True)

        logged = row["pe_diag"]
        n_calib_total += 1
        match = (sorted(diag["kept"]) == sorted(logged["kept"]) and
                 sorted(diag["dropped"]) == sorted(logged["dropped"]) and
                 diag["n_frames"] == logged["n_frames"])
        if match:
            n_calib_match += 1

        run_sel, run_info = run_based_select(sims, fg.frame_idx, diag["kept"], tau, GLOBAL_CAP)

        results.append({
            "video_name": vname,
            "question": row["question"],
            "duration_bucket": row.get("task_type"),
            "duration_sec": row.get("duration"),
            "calib_match": match,
            "recomputed_kept": diag["kept"],
            "recomputed_dropped": diag["dropped"],
            "recomputed_n_frames": diag["n_frames"],
            "logged_kept": logged["kept"],
            "logged_dropped": logged["dropped"],
            "logged_n_frames": logged["n_frames"],
            "deployed_sel": sel,
            "run_sel": run_sel,
            "run_n_candidates": run_info["n_candidates"],
            "jaccard": jaccard(sel, run_sel),
            "n_terms_total": len(qterms),
        })
        if (i + 1) % 25 == 0:
            print(f"  ...{i+1}/{len(sample_rows)} rows, elapsed {time.time()-t_start:.0f}s", flush=True)

    print(f"[calibration] cache misses: {n_cache_miss}  matched: {n_calib_match}/{n_calib_total} "
          f"({100.0*n_calib_match/max(1,n_calib_total):.1f}%)")

    json.dump({
        "meta": {
            "n_pool_rows": len(pe_rows), "n_pool_videos": len(videos), "n_dupe_dropped": n_dupe_dropped,
            "n_sample_videos": len(sample_videos), "n_sample_rows": len(sample_rows),
            "n_cache_miss": n_cache_miss, "n_calib_match": n_calib_match, "n_calib_total": n_calib_total,
        },
        "rows": results,
    }, open(os.path.join(EXP_DIR, "raw_results.json"), "w"))
    print(f"[done] wrote raw_results.json in {time.time()-t_start:.0f}s")


if __name__ == "__main__":
    main()
