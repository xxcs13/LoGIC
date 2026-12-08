"""M1bc (0-GPU, descriptive only): "scene-bounded extension" variant of the deployed PE frame
selection -- identical to m1bb's measured "run-extension" EXCEPT the extension boundary is further
intersected with the frame's containing PE-scene.

CPU ONLY. Env: conda `pe`, PE_TEXT_ONLY=1, CUDA_VISIBLE_DEVICES="" (set below before `import torch`),
PYTHONPATH=/share/LoGIC. Read-only: reuses the exact machinery of
eval/exp/m1bb_run_extension_2026-07-21/analysis.py -- same 150-row seed-0 sample (912 PE-routed rows
over 304 unique videos -> first 50 videos by sha256(f"0:{video}") hash -> 150 rows), same qterms
reconstruction, same calibration approach (recompute sims/tau/diag via FrameGraph.from_video +
embed_text + chance_sharpness + select_from_sims against the deployed row["pe_diag"]); expect ~134/150
exact matches with occasional +/-1-frame fp-boundary diffs (matches the m1bb report). Never re-embeds
frames, never touches GPU, never writes outside this experiment directory.

m1bb's analysis.py is loaded via importlib under a private module name (NOT "analysis") so that its
own internal `from analysis import (...)` (which pulls in m1b's build_qterms / clusters_of / jaccard /
constants) resolves to m1b's file, not to itself -- avoids a self-referential circular import. This
gives us, in one load, every shared primitive m1bb already verified: build_qterms, clusters_of,
jaccard, term_above_null, term_frame_null_det, OUTPUT_JSON, STRIDE, K_PER_TERM, GLOBAL_CAP, MODEL_ID,
SEED, N_VIDEOS.

FROZEN SPEC -- "scene-bounded extension" (no tuning, descriptive only):
  Identical to m1bb's run-extension EXCEPT: for each (S-frame, passed-term) detection pair, extend NOT
  to the maximal above-null run but to the INTERSECTION of that run with the frame's containing SCENE.
  Scenes come from utils/recur_count/segment.py::scene_bounds_from_emb(emb, idx, max_scenes) at the
  video's own natural granularity:
    natural = int((adj < adj.median() - adj.std()).sum())   # same primitive as scene_run_count
    max_scenes = max(1, natural)                             # gmax clamp NOT applied; min 1
  Scene bounds computed ONCE per video from the SAME cached embeddings (fg.emb, fg.frame_idx) used for
  the deployed selection and its calibration -- no re-embedding, no GPU.
  Extension frames must be (i) above-null for the term (same k=1 point test against the SAME
  term-level tau), (ii) contiguous with the detection (adjacent stride-2 row positions), AND (iii)
  within the detection's scene (row-position range derived from the scene's raw-index bounds).
  Everything else identical to m1bb: union with S, S never removed, cap 96, prominence-desc/row-asc
  tie-broken truncation (S-frames never compete for eviction).

Side-by-side comparison: for each sampled row, joins against
eval/exp/m1bb_run_extension_2026-07-21/raw_results.json (same rows, keyed by (video_name, question))
to report Jaccard(S_ext_scene, S_ext_run) directly, without recomputing the run-extension variant.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("PE_TEXT_ONLY", "1")

import hashlib
import importlib.util
import json
import sys
import time

import torch
torch.set_num_threads(8)

sys.path.insert(0, "/share/LoGIC")
os.chdir("/share/LoGIC")  # FrameGraph.from_video resolves the cache dir relative to cwd

from utils.pe_rag import FrameGraph
from utils.pe_rag.encoder import embed_text
from utils.pe_rag.retrieve import chance_sharpness
from utils.recur_count.segment import scene_bounds_from_emb

EXP_DIR = "/share/LoGIC/eval/exp/m1bc_scene_extension_2026-07-21"
M1BB_DIR = "/share/LoGIC/eval/exp/m1bb_run_extension_2026-07-21"
M1BB_RAW = os.path.join(M1BB_DIR, "raw_results.json")


def _load_module(mod_name, file_path):
    """Load file_path as a module under a private name, distinct from any name it imports (Rule 5:
    reuse m1bb's already-verified primitives rather than re-implementing them; distinct name avoids
    the self-referential `from analysis import ...` collision m1bb's own file contains)."""
    spec = importlib.util.spec_from_file_location(mod_name, file_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


m1bb = _load_module("m1bb_analysis_private", os.path.join(M1BB_DIR, "analysis.py"))

build_qterms = m1bb.build_qterms
clusters_of = m1bb.clusters_of
jaccard = m1bb.jaccard
term_above_null = m1bb.term_above_null
term_frame_null_det = m1bb.term_frame_null_det
OUTPUT_JSON = m1bb.OUTPUT_JSON
STRIDE = m1bb.STRIDE
K_PER_TERM = m1bb.K_PER_TERM
GLOBAL_CAP = m1bb.GLOBAL_CAP
MODEL_ID = m1bb.MODEL_ID
SEED = m1bb.SEED
N_VIDEOS = m1bb.N_VIDEOS


def natural_scene_count(emb):
    """Same primitive as utils/recur_count/segment.py::scene_run_count's `natural`, WITHOUT the
    gmax=min(natural,60) clamp -- per spec, use natural directly (min 1)."""
    E = emb / (emb.norm(dim=-1, keepdim=True) + 1e-6)
    adj = (E[:-1] * E[1:]).sum(-1)
    natural = int((adj < adj.median() - adj.std()).sum())
    return max(1, natural)


def scene_row_bounds_for_video(fg):
    """Scene bounds (once per video) as row-position ranges [row_lo, row_hi) over fg's own stride-2
    grid, converted from scene_bounds_from_emb's raw-index (lo, hi) half-open ranges."""
    emb = fg.emb.float()
    idx = fg.frame_idx
    max_scenes = natural_scene_count(emb)
    raw_bounds = scene_bounds_from_emb(emb, idx, max_scenes)
    frame_idx_list = fg.frame_idx.tolist()
    pos_of = {int(f): p for p, f in enumerate(frame_idx_list)}
    n = len(frame_idx_list)
    row_bounds = []
    for lo, hi in raw_bounds:
        row_lo = pos_of[int(lo)]
        row_hi = pos_of[int(hi)] if int(hi) in pos_of else n
        row_bounds.append((row_lo, row_hi))
    return row_bounds, len(raw_bounds)


def scene_of_row(r, scene_row_bounds, n):
    for lo, hi in scene_row_bounds:
        if lo <= r < hi:
            return lo, hi
    return 0, n  # defensive; scenes tile [0, n) exactly so this should never trigger


def maximal_run_containing_scene(above, r, scene_lo, scene_hi):
    """Maximal contiguous True-run in `above` containing row r, clipped to [scene_lo, scene_hi)."""
    s = r
    while s - 1 >= scene_lo and above[s - 1]:
        s -= 1
    e = r
    while e + 1 < scene_hi and above[e + 1]:
        e += 1
    return s, e


def scene_extension_select(sims, kept_terms, tau, S_rows, k_per_term, global_cap, scene_row_bounds):
    """Identical structure to m1bb's run_extension_select, except maximal_run_containing is replaced
    by maximal_run_containing_scene (intersect with the detection's containing scene). S rows are
    never removed."""
    n = sims.shape[0]
    above_by_term, mu_by_term = {}, {}
    for j in kept_terms:
        above, mu = term_above_null(sims, j, tau)
        above_by_term[j] = above
        mu_by_term[j] = mu

    pair_runs = []
    per_row_max_run = {}
    for r in S_rows:
        s_lo, s_hi = scene_of_row(r, scene_row_bounds, n)
        best = 0
        for j in kept_terms:
            det = term_frame_null_det(sims, j, mu_by_term[j], tau, k_per_term)
            if r in det:
                s, e = maximal_run_containing_scene(above_by_term[j], r, s_lo, s_hi)
                run_len = e - s + 1
                pair_runs.append((r, j, s, e))
                best = max(best, run_len)
        per_row_max_run[r] = best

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

    m1bb_raw = json.load(open(M1BB_RAW))
    m1bb_by_key = {(r["video_name"], r["question"]): r for r in m1bb_raw["rows"]}
    print(f"[join] m1bb rows available for comparison: {len(m1bb_by_key)}")

    fg_cache = {}
    scene_cache = {}  # video_name -> (scene_row_bounds, n_scenes)
    results = []
    n_cache_miss = 0
    n_calib_match = 0
    n_calib_total = 0
    n_join_miss = 0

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
            if fg is not None:
                scene_cache[vname] = scene_row_bounds_for_video(fg)
        fg = fg_cache[vname]
        if fg is None:
            n_cache_miss += 1
            continue
        scene_row_bounds, n_scenes = scene_cache[vname]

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

        frame_idx_list = fg.frame_idx.tolist()
        pos_of = {int(f): p for p, f in enumerate(frame_idx_list)}
        S_rows = sorted(pos_of[f] for f in sel)

        ext = scene_extension_select(sims, diag["kept"], tau, S_rows, K_PER_TERM, GLOBAL_CAP,
                                      scene_row_bounds)

        S_raw = sorted(int(frame_idx_list[r]) for r in S_rows)
        ext_raw = sorted(int(frame_idx_list[r]) for r in ext["final_rows"])
        added_raw_precap = sorted(int(frame_idx_list[r]) for r in ext["added_rows_precap"])

        # singleton-in-S diagnostic (same convention as m1bb): for each S row, largest scene-clipped
        # above-null run it belonged to (over terms it passed).
        s_cluster_sizes = clusters_of(S_raw, STRIDE)
        singleton_S_rows = []
        idx_ptr = 0
        for sz in s_cluster_sizes:
            for _ in range(sz):
                if sz == 1:
                    singleton_S_rows.append(S_rows[idx_ptr])
                idx_ptr += 1

        key = (vname, row["question"])
        m1bb_row = m1bb_by_key.get(key)
        if m1bb_row is None:
            n_join_miss += 1
            jaccard_scene_vs_run = None
        else:
            jaccard_scene_vs_run = jaccard(ext_raw, m1bb_row["S_ext"])

        results.append({
            "video_name": vname,
            "question": row["question"],
            "duration_bucket": row.get("task_type"),
            "duration_sec": row.get("duration"),
            "calib_match": match,
            "kept_terms": diag["kept"],
            "n_terms_total": len(qterms),
            "n_scenes": n_scenes,
            "S": S_raw,
            "S_ext_scene": ext_raw,
            "added_frames_precap": added_raw_precap,
            "n_S": len(S_raw),
            "n_S_ext_scene": len(ext_raw),
            "n_added_precap": len(added_raw_precap),
            "n_added_final": len(ext_raw) - len(S_raw),
            "jaccard_S_Sextscene": jaccard(S_raw, ext_raw),
            "jaccard_Sextscene_Sextrun": jaccard_scene_vs_run,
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
    print(f"[join] m1bb-row misses: {n_join_miss}")

    json.dump({
        "meta": {
            "n_pool_rows": len(pe_rows), "n_pool_videos": len(videos), "n_dupe_dropped": n_dupe_dropped,
            "n_sample_videos": len(sample_videos), "n_sample_rows": len(sample_rows),
            "n_cache_miss": n_cache_miss, "n_calib_match": n_calib_match, "n_calib_total": n_calib_total,
            "n_join_miss": n_join_miss,
        },
        "rows": results,
    }, open(os.path.join(EXP_DIR, "raw_results.json"), "w"))
    print(f"[done] wrote raw_results.json in {time.time()-t_start:.0f}s")


if __name__ == "__main__":
    main()
