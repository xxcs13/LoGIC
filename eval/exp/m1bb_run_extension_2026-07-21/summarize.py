"""Summary tables over eval/exp/m1bb_run_extension_2026-07-21/raw_results.json (produced by
analysis.py). Read-only, no GPU, no model loads. Reuses clusters_of/STRIDE from
eval/exp/m1b_selection_scatter_2026-07-21/analysis.py rather than re-implementing them (Rule 5).
"""
import json
import os
import statistics as st
import sys
from collections import Counter

sys.path.insert(0, "/share/LoGIC/eval/exp/m1b_selection_scatter_2026-07-21")
from analysis import clusters_of, STRIDE  # noqa: E402

EXP_DIR = os.path.dirname(__file__)
RAW = os.path.join(EXP_DIR, "raw_results.json")


def cluster_stats(sel_lists):
    total_frames = singleton_frames = clustered_frames = n_clusters = 0
    size_counter = Counter()
    for sel in sel_lists:
        for sz in clusters_of(sorted(sel), STRIDE):
            size_counter[sz] += 1
            n_clusters += 1
            total_frames += sz
            if sz == 1:
                singleton_frames += 1
            else:
                clustered_frames += sz
    return {
        "n_rows": len(sel_lists), "total_frames": total_frames, "n_clusters": n_clusters,
        "singleton_frames": singleton_frames, "clustered_frames": clustered_frames,
        "frac_frames_singleton": singleton_frames / total_frames if total_frames else float("nan"),
        "frac_frames_in_clusters_ge2": clustered_frames / total_frames if total_frames else float("nan"),
        "mean_frames_per_row": total_frames / len(sel_lists) if sel_lists else float("nan"),
    }


def fmt_quantiles(vals):
    if not vals:
        return {}
    vs = sorted(vals)
    return {
        "n": len(vs), "mean": round(st.mean(vs), 3), "median": st.median(vs),
        "min": vs[0], "max": vs[-1], "p25": vs[len(vs) // 4], "p75": vs[(3 * len(vs)) // 4],
    }


def main():
    d = json.load(open(RAW))
    rows = d["rows"]
    meta = d["meta"]
    print("meta:", json.dumps(meta, indent=2))

    print("\n=== (0) calibration (sanity, informational) ===")
    print(f"matched {meta['n_calib_match']}/{meta['n_calib_total']} "
          f"({100.0*meta['n_calib_match']/meta['n_calib_total']:.1f}%), cache misses {meta['n_cache_miss']}")

    n = len(rows)

    print("\n=== (1) |S| / |S_ext| / added frames, and extension-is-noop rate ===")
    n_S = [r["n_S"] for r in rows]
    n_Sext = [r["n_S_ext"] for r in rows]
    n_added_precap = [r["n_added_precap"] for r in rows]
    n_added_final = [r["n_added_final"] for r in rows]
    n_noop = sum(1 for r in rows if r["extension_is_noop"])
    print("|S| (deployed):", json.dumps(fmt_quantiles(n_S)))
    print("|S_ext| (final, post-cap):", json.dumps(fmt_quantiles(n_Sext)))
    print("added frames (pre-cap):", json.dumps(fmt_quantiles(n_added_precap)))
    print("added frames (final, post-cap):", json.dumps(fmt_quantiles(n_added_final)))
    print(f"rows where extension adds NOTHING (all passing (frame,term) runs are length-1): "
          f"{n_noop}/{n} ({100.0*n_noop/n:.1f}%)")

    print("\n=== (2) Jaccard(S, S_ext) ===")
    jac = [r["jaccard_S_Sext"] for r in rows]
    print(json.dumps(fmt_quantiles(jac)))
    print(f"rows with jaccard==1.0 (no net change after cap): "
          f"{sum(1 for j in jac if j == 1.0)}/{n}")

    print("\n=== (3) singleton-frame fraction before (S) vs after (S_ext) [LOAD-BEARING] ===")
    S_lists = [r["S"] for r in rows]
    Sext_lists = [r["S_ext"] for r in rows]
    before = cluster_stats(S_lists)
    after = cluster_stats(Sext_lists)
    print("[S / deployed]", json.dumps(before, indent=2))
    print("[S_ext / extended, post-cap]", json.dumps(after, indent=2))

    all_singleton_max_run = [v for r in rows for v in r["singleton_S_rows_max_run"]]
    n_true_isolated = sum(1 for v in all_singleton_max_run if v == 1)
    n_had_neighbor = sum(1 for v in all_singleton_max_run if v > 1)
    n_sing = len(all_singleton_max_run)
    print(f"\nOf the {n_sing} S-frames that are singletons in the DEPLOYED clustering:")
    print(f"  true isolated (max run len == 1 for every term it passed -> NO above-null neighbor, "
          f"extension structurally cannot help): {n_true_isolated}/{n_sing} "
          f"({100.0*n_true_isolated/n_sing:.1f}%)" if n_sing else "  (none)")
    print(f"  has >=1 above-null neighbor on some passed term (max run len > 1): "
          f"{n_had_neighbor}/{n_sing} ({100.0*n_had_neighbor/n_sing:.1f}%)" if n_sing else "")

    print("\n=== (4) cap-truncation frequency ===")
    n_trunc = sum(1 for r in rows if r["truncated"])
    trunc_amounts = [r["n_truncated"] for r in rows if r["truncated"]]
    print(f"rows where |S union extensions| > 96 (cap binds): {n_trunc}/{n} ({100.0*n_trunc/n:.1f}%)")
    if trunc_amounts:
        print("frames truncated, among binding rows:", json.dumps(fmt_quantiles(trunc_amounts)))
    else:
        print("frames truncated: n/a (cap never binds in this sample)")

    print("\n=== (5) by-row distribution of largest added run length ===")
    largest_run = [r["largest_run_len_row"] for r in rows]
    print(json.dumps(fmt_quantiles(largest_run)))
    print("distribution:", json.dumps(dict(sorted(Counter(largest_run).items()))))

    print("\n=== by duration bucket ===")
    buckets = sorted(set(r["duration_bucket"] for r in rows), key=lambda b: (b is None, b))
    for b in buckets:
        sub = [r for r in rows if r["duration_bucket"] == b]
        added = [r["n_added_final"] for r in sub]
        jacs = [r["jaccard_S_Sext"] for r in sub]
        noop = sum(1 for r in sub if r["extension_is_noop"])
        print(f"  {b}: n={len(sub)}  added(final) mean={st.mean(added):.2f} median={st.median(added)}  "
              f"jaccard mean={st.mean(jacs):.3f}  noop={noop}/{len(sub)}")


if __name__ == "__main__":
    main()
