"""M1bb (0-GPU, descriptive only): "run-extension" variant of the deployed PE frame selection.

CPU ONLY. Env: conda `pe`, PE_TEXT_ONLY=1, CUDA_VISIBLE_DEVICES="" (set below before `import torch`),
PYTHONPATH=/share/LoGIC. Read-only: reuses the exact machinery of
eval/exp/m1b_selection_scatter_2026-07-21/analysis.py -- same 150-row seed-0 sample (912 PE-routed
rows over 304 unique videos -> first 50 videos by sha256(f"0:{video}") hash -> 150 rows), same
qterms reconstruction (build_qterms, byte-identical to Mosaic.pe_predict's qterms=None path), same
calibration approach (recompute sims/tau/diag via FrameGraph.from_video + embed_text + chance_sharpness
+ select_from_sims against the deployed row["pe_diag"]); expect ~134/150 exact matches with occasional
+/-1-frame fp-boundary diffs (benign, matches the 07-21 report). Never re-embeds frames, never touches
GPU, never writes outside this experiment directory.

FROZEN SPEC -- "run-extension" (no tuning, descriptive only):
  Start from the DEPLOYED selection S = diag["kept"] terms' frame_null-filtered, globally-reranked,
  cap-96 selection (fg.select_from_sims(..., frame_null=True), IDENTICAL call to the deployed path and
  to m1b's calibration recomputation).
  For each surviving term j (j in diag["kept"]) and each frame f in S that PASSED term j's frame_null
  test (i.e. f is in term j's top-k_per_term AND sims[f,j] - mean_i(sims[i,j]) > tau -- the same
  per-frame test _select_topk's frame_null branch applies), EXTEND f to its maximal contiguous run of
  frames whose per-frame prominence for term j exceeds the SAME term-level tau (k=1 point-wise test,
  sims[i,j] - mean_i(sims[i,j]) > tau, evaluated over ALL frames, not just term j's top-k; contiguity =
  adjacent row positions in the stride-sampled index, which utils/pe_rag/index.py builds as an exact
  arithmetic sequence range(0, len, stride) -- so adjacent row == raw index differing by exactly
  `stride`, identical to m1b's clusters_of adjacency rule).
  Union all per-(frame, term) extension runs with S. DEPLOYED FRAMES ARE NEVER REMOVED.
  If |S union extensions| > global_cap (96): keep all of S; add extension frames (S-frames never
  compete for eviction) in descending max-over-kept-terms prominence order
  (score_i = max_j (sims[i,j] - mean_i(sims[i,j])) for j in diag["kept"]) until the cap is reached;
  report how often this truncation binds and how many frames it drops.
  A term that produces zero qualifying (frame, term) run pairs contributes nothing -- no fallback
  invented, matching m1b's run_based_select convention.

Distinguishes: "extension adds nothing because the frame is a true singleton spike with no
above-null neighbor on the SAME term's chance-null test" (the load-bearing question -- if true for
most frames, the whole design is inert) vs "extension is discarded by the cap".
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("PE_TEXT_ONLY", "1")

import hashlib
import json
import statistics as st
import sys
import time
from collections import Counter

import torch
torch.set_num_threads(8)

sys.path.insert(0, "/share/LoGIC")
sys.path.insert(0, "/share/LoGIC/eval/exp/m1b_selection_scatter_2026-07-21")
os.chdir("/share/LoGIC")  # FrameGraph.from_video resolves the cache dir relative to cwd

from utils.pe_rag import FrameGraph
from utils.pe_rag.encoder import embed_text
from utils.pe_rag.retrieve import chance_sharpness

# Reuse the m1b machinery verbatim (Rule 5: shared primitives live in exactly one place).
from analysis import (   # noqa: E402  (eval/exp/m1b_selection_scatter_2026-07-21/analysis.py)
    build_qterms, clusters_of, jaccard,
    OUTPUT_JSON, STRIDE, K_PER_TERM, GLOBAL_CAP, MODEL_ID, SEED, N_VIDEOS,
)

EXP_DIR = "/share/LoGIC/eval/exp/m1bb_run_extension_2026-07-21"


def term_above_null(sims, j, tau):
    """Full [N] boolean list: sims[i,j] - mean_i(sims[i,j]) > tau, over ALL frames (k=1 point test)."""
    col = sims[:, j]
    mu = float(col.mean())
    above = ((col - mu) > tau).tolist()
    return above, mu


def term_frame_null_det(sims, j, mu, tau, k):
    """Row positions passing term j's DEPLOYED frame_null test: in j's top-k AND above-null.
    Mirrors utils/pe_rag/retrieve.py _select_topk's frame_null branch exactly."""
    col = sims[:, j]
    n = col.shape[0]
    top = torch.topk(col, min(k, n))
    return set(int(i) for v, i in zip(top.values.tolist(), top.indices.tolist()) if v - mu > tau)


def maximal_run_containing(above, r):
    """above: list[bool] (row order); r: row index with above[r] True. Maximal contiguous True-run
    containing r, as (start, end) row positions inclusive."""
    n = len(above)
    s = r
    while s - 1 >= 0 and above[s - 1]:
        s -= 1
    e = r
    while e + 1 < n and above[e + 1]:
        e += 1
    return s, e


def run_extension_select(sims, kept_terms, tau, S_rows, k_per_term, global_cap):
    """S_rows: sorted row positions of the deployed selection. Returns a dict of diagnostics; never
    removes an S row."""
    n = sims.shape[0]
    above_by_term, mu_by_term = {}, {}
    for j in kept_terms:
        above, mu = term_above_null(sims, j, tau)
        above_by_term[j] = above
        mu_by_term[j] = mu

    pair_runs = []          # (row, term, start, end) for every (S-frame, passed-term) pair
    per_row_max_run = {}    # S-row -> largest run length (over terms it passed) it belongs to
    for r in S_rows:
        best = 0
        for j in kept_terms:
            det = term_frame_null_det(sims, j, mu_by_term[j], tau, k_per_term)
            if r in det:
                s, e = maximal_run_containing(above_by_term[j], r)
                run_len = e - s + 1
                pair_runs.append((r, j, s, e))
                best = max(best, run_len)
        per_row_max_run[r] = best  # >=1 always: r passed frame_null for >=1 term => above[r] True

    ext_rows = set(S_rows)
    for (_, _, s, e) in pair_runs:
        ext_rows.update(range(s, e + 1))
    added_rows_precap = sorted(ext_rows - set(S_rows))

    def prom_score(row):
        return max((float(sims[row, j]) - mu_by_term[j]) for j in kept_terms) if kept_terms else 0.0

    n_precap = len(S_rows) + len(added_rows_precap)
    truncated = n_precap > global_cap
    if truncated:
        budget = max(0, global_cap - len(S_rows))
        added_sorted = sorted(added_rows_precap, key=lambda r: -prom_score(r))
        kept_added = added_sorted[:budget]
        n_truncated = len(added_rows_precap) - len(kept_added)
        final_rows = sorted(set(S_rows) | set(kept_added))
    else:
        n_truncated = 0
        final_rows = sorted(ext_rows)

    largest_run_len = max((e - s + 1 for (_, _, s, e) in pair_runs), default=0)

    return {
        "pair_runs": pair_runs,
        "per_row_max_run": per_row_max_run,
        "added_rows_precap": added_rows_precap,
        "final_rows": final_rows,
        "n_precap": n_precap,
        "truncated": truncated,
        "n_truncated": n_truncated,
        "largest_run_len": largest_run_len,
    }


def main():
    t_start = time.time()
    rows = json.load(open(OUTPUT_JSON))
    pe_rows = [r for r in rows if r.get("pe_diag") is not None]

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

        # S as row positions (frame_idx is an exact arithmetic sequence, so raw value <-> row position
        # is a simple linear map; build the lookup defensively rather than assume it).
        frame_idx_list = fg.frame_idx.tolist()
        pos_of = {int(f): p for p, f in enumerate(frame_idx_list)}
        S_rows = sorted(pos_of[f] for f in sel)

        ext = run_extension_select(sims, diag["kept"], tau, S_rows, K_PER_TERM, GLOBAL_CAP)

        S_raw = sorted(int(frame_idx_list[r]) for r in S_rows)
        ext_raw = sorted(int(frame_idx_list[r]) for r in ext["final_rows"])
        added_raw_precap = sorted(int(frame_idx_list[r]) for r in ext["added_rows_precap"])

        # singleton-in-S diagnostic: for each S row, is it a singleton in S's own clustering, and what
        # was the largest above-null run it belonged to (over terms it passed)?
        s_cluster_sizes = clusters_of(S_raw, STRIDE)
        # map each S_raw frame back to its cluster size for the singleton breakdown
        singleton_S_rows = []
        cur = 0
        idx_ptr = 0
        for sz in s_cluster_sizes:
            for _ in range(sz):
                if sz == 1:
                    singleton_S_rows.append(S_rows[idx_ptr])
                idx_ptr += 1

        results.append({
            "video_name": vname,
            "question": row["question"],
            "duration_bucket": row.get("task_type"),
            "duration_sec": row.get("duration"),
            "calib_match": match,
            "kept_terms": diag["kept"],
            "n_terms_total": len(qterms),
            "S": S_raw,
            "S_ext": ext_raw,
            "added_frames_precap": added_raw_precap,
            "n_S": len(S_raw),
            "n_S_ext": len(ext_raw),
            "n_added_precap": len(added_raw_precap),
            "n_added_final": len(ext_raw) - len(S_raw),
            "jaccard_S_Sext": jaccard(S_raw, ext_raw),
            "truncated": ext["truncated"],
            "n_precap": ext["n_precap"],
            "n_truncated": ext["n_truncated"],
            "largest_run_len_row": ext["largest_run_len"],
            "extension_is_noop": len(added_raw_precap) == 0,
            "singleton_S_rows_max_run": [ext["per_row_max_run"][r] for r in singleton_S_rows],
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
