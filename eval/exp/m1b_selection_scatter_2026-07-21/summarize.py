"""Summary tables over eval/exp/m1b_selection_scatter_2026-07-21/raw_results.json (produced by
analysis.py). Read-only, no GPU, no model loads -- pure python/json over the already-computed
selections. Reuses clusters_of/jaccard from analysis.py rather than re-implementing them (Rule 5).
"""
import json
import os
import statistics as st
from collections import Counter

import sys
sys.path.insert(0, os.path.dirname(__file__))
from analysis import clusters_of, STRIDE  # noqa: E402

EXP_DIR = os.path.dirname(__file__)
RAW = os.path.join(EXP_DIR, "raw_results.json")


def cluster_stats(sel_lists):
    """sel_lists: list of per-row ascending raw-frame-index selections.
    Returns dict: n_frames, n_singleton_frames, n_clustered_frames, frac_clustered,
    cluster_size_counter (Counter over ALL clusters, all rows)."""
    total_frames = 0
    singleton_frames = 0
    clustered_frames = 0
    size_counter = Counter()
    n_clusters = 0
    for sel in sel_lists:
        sizes = clusters_of(sorted(sel), STRIDE)
        for sz in sizes:
            size_counter[sz] += 1
            n_clusters += 1
            total_frames += sz
            if sz == 1:
                singleton_frames += sz
            else:
                clustered_frames += sz
    return {
        "n_rows": len(sel_lists),
        "total_frames": total_frames,
        "n_clusters": n_clusters,
        "singleton_frames": singleton_frames,
        "clustered_frames": clustered_frames,
        "frac_frames_in_clusters_ge2": clustered_frames / total_frames if total_frames else float("nan"),
        "frac_frames_singleton": singleton_frames / total_frames if total_frames else float("nan"),
        "mean_frames_per_row": total_frames / len(sel_lists) if sel_lists else float("nan"),
        "cluster_size_dist": dict(sorted(size_counter.items())),
    }


def fmt_quantiles(vals):
    if not vals:
        return {}
    vals_sorted = sorted(vals)
    return {
        "n": len(vals), "mean": st.mean(vals), "median": st.median(vals),
        "stdev": st.pstdev(vals) if len(vals) > 1 else 0.0,
        "min": vals_sorted[0], "max": vals_sorted[-1],
        "p25": vals_sorted[len(vals_sorted) // 4],
        "p75": vals_sorted[(3 * len(vals_sorted)) // 4],
    }


def main():
    d = json.load(open(RAW))
    rows = d["rows"]
    meta = d["meta"]
    print("meta:", json.dumps(meta, indent=2))

    print("\n=== (1) calibration ===")
    print(f"matched {meta['n_calib_match']}/{meta['n_calib_total']} "
          f"({100.0*meta['n_calib_match']/meta['n_calib_total']:.1f}%), cache misses {meta['n_cache_miss']}")

    def block(sub_rows, label):
        dep_sel = [r["deployed_sel"] for r in sub_rows]
        run_sel = [r["run_sel"] for r in sub_rows]
        dep_stats = cluster_stats(dep_sel)
        run_stats = cluster_stats(run_sel)
        jaccards = [r["jaccard"] for r in sub_rows]
        deltas = [len(r["run_sel"]) - len(r["deployed_sel"]) for r in sub_rows]
        n_lt07 = sum(1 for j in jaccards if j < 0.7)
        n_empty_run = sum(1 for r in sub_rows if len(r["run_sel"]) == 0)
        print(f"\n--- {label} (n={len(sub_rows)} rows) ---")
        print("[deployed]", json.dumps(dep_stats, indent=2))
        print("[run-based]", json.dumps(run_stats, indent=2))
        print("[jaccard deployed-vs-run]", json.dumps(fmt_quantiles(jaccards), indent=2))
        print(f"[jaccard < 0.7] {n_lt07}/{len(sub_rows)} ({100.0*n_lt07/len(sub_rows):.1f}%)")
        print(f"[run_sel empty (zero qualifying runs)] {n_empty_run}/{len(sub_rows)} "
              f"({100.0*n_empty_run/len(sub_rows):.1f}%)")
        print("[frames-fed delta run-deployed]", json.dumps(fmt_quantiles(deltas), indent=2))

    block(rows, "ALL SAMPLED ROWS")

    buckets = sorted(set(r["duration_bucket"] for r in rows), key=lambda b: (b is None, b))
    for b in buckets:
        sub = [r for r in rows if r["duration_bucket"] == b]
        block(sub, f"duration_bucket={b}")


if __name__ == "__main__":
    main()
