"""Exact paired-change counts (Cap-450 vs Ours) and Module-I selected-frame statistics.

Question: for the six matched host x benchmark comparisons in the headline table, how many
questions did the deployed system actually flip -- corrected (wrong -> right), regressed
(right -> wrong), left unchanged-correct, left unchanged-wrong -- rather than only the net
percentage-point delta; and, from the deployed "Ours" dumps, what do Module-I's selected-frame
counts and routed coverage look like per cell.

Method: load each Cap-450 and "Ours" prediction dump, join rows on `row_idx` when both dumps
carry it, otherwise on the (video_name, question, candidates) tuple (VideoMME Cap-450 dumps
predate the row_idx field but that tuple is unique per row in every dump checked). Correctness
is `pred == answer`. Paired counts are computed only over rows present in both dumps; for LVB,
Cap-450 has 1321 rows and Ours has 1337, so the extra Ours-only rows are reported separately
alongside both denominators, per the LVB caveat. Table 2 reads `pe_diag` from the six "Ours"
dumps only: a row is "gated" (Module-I routed) when `pe_diag` is non-null.

Verification required before any Cap-450 dump is used (all three, every cell):
  (a) row count equals the expected N for the benchmark (2174 MLVU, 2700 VideoMME, 1337 or 1321 LVB
      for these older dumps, vs. 1337 for the current LVB pool);
  (b) zero rows with non-null pe_diag and zero rows with non-null z_prior, which proves no
      module fired during that deployment;
  (c) overall accuracy matches the canonical value within 0.1pp.
A cell whose dump cannot be located, or fails any check, is reported MISSING and excluded from
the paired table -- it is never swapped for a different, unverified run.
"""
from __future__ import annotations

import json
import os

os.chdir("/share/logic")

EXPECTED_N = {"mlvu": 2174, "videomme": 2700, "lvb": 1321}
CANON_ACC = {
    ("qwen25vl", "mlvu"): 72.1,
    ("qwen25vl", "videomme"): 72.9,
    ("qwen25vl", "lvb"): 62.0,
    ("qwen2vl", "mlvu"): 70.4,
    ("qwen2vl", "videomme"): 70.7,
    ("qwen2vl", "lvb"): 57.5,
}

# (host label, host key, benchmark label, benchmark key, Cap-450 path or None, Ours path,
#  reason the Cap-450 dump is missing/unverifiable -- None when a verified dump was found)
CELLS = [
    ("Qwen2.5-VL", "qwen25vl", "MLVU", "mlvu",
     "eval/exp/lad_mlvu_uniform_q25_2026-07-31/qwenvl25_7b/mlvu/output.json",
     "eval/exp/final_mlvu_q25_2026-07-30/qwenvl25_7b/mlvu/output.json", None),
    ("Qwen2.5-VL", "qwen25vl", "VideoMME", "videomme",
     "eval/exp/lad_videomme_uniform_q25_2026-07-31/qwenvl25_7b/videomme/output.json",
     "eval/exp/final_videomme_q25_2026-07-30/qwenvl25_7b/videomme/output.json", None),
    ("Qwen2.5-VL", "qwen25vl", "LVB", "lvb",
     "eval/exp/lad_lvb_uniform_q25_2026-07-31/qwenvl25_7b/lvb/output.json",
     "eval/exp/final_lvb_q25_2026-07-30/qwenvl25_7b/lvb/output.json", None),
    ("Qwen2-VL", "qwen2vl", "MLVU", "mlvu", None,
     "eval/exp/final_mlvu_q2vl_2026-07-30/qwenvl2_7b/mlvu/output.json",
     "no module-free dump exists: every eval/exp/*/qwenvl2_7b/mlvu/output.json found has "
     "non-null pe_diag/z_prior rows (a module fired); the clean-baseline launcher "
     "script/4gpu_run_mlvu_own_baseline_only_qwen2vl_rag.sh targets "
     "eval/exp/mlvu_own_baseline_only_qwen2vl_2026-07-19, which has no output directory"),
    ("Qwen2-VL", "qwen2vl", "VideoMME", "videomme", None,
     "eval/exp/final_videomme_q2vl_2026-07-30/qwenvl2_7b/videomme/output.json",
     "eval/exp/videomme_own_baseline_qwen2vl_2026-07-18 (the only qwenvl2_7b VideoMME dump "
     "named 'baseline') is launched by script/4gpu_run_vmme_own_baseline_qwen2vl_rag.sh with "
     "--enable_pe_retrieve --enable_decode --enable_event_order, so it is not Cap-450; the "
     "clean-baseline launcher script/4gpu_run_vmme_own_baseline_only_qwen2vl_rag.sh targets "
     "eval/exp/videomme_own_baseline_only_qwen2vl_2026-07-19, which has no output directory"),
    ("Qwen2-VL", "qwen2vl", "LVB", "lvb",
     "eval/exp/lvb_q2vl_baseline_2026-07-23/qwenvl2_7b/lvb/output.json",
     "eval/exp/final_lvb_q2vl_2026-07-30/qwenvl2_7b/lvb/output.json", None),
]


def load_rows(path):
    d = json.load(open(path))
    return d["output"] if isinstance(d, dict) and "output" in d else d


def correct(r):
    return r.get("pred") == r.get("answer")


def verify_cap450(path, bench_key, host_key):
    """Apply checks (a)/(b)/(c) to a candidate Cap-450 dump; return (ok, report_line)."""
    rows = load_rows(path)
    n = len(rows)
    n_pe = sum(1 for r in rows if r.get("pe_diag") is not None)
    n_zp = sum(1 for r in rows if r.get("z_prior") is not None)
    n_correct = sum(1 for r in rows if correct(r))
    acc = 100.0 * n_correct / n if n else 0.0
    canon = CANON_ACC[(host_key, bench_key)]
    # LVB Cap-450 dumps predate the 1337-row pool and were run on the older 1321-row pool.
    accepted_n = {1321, 1337} if bench_key == "lvb" else {EXPECTED_N[bench_key]}
    ok_n = n in accepted_n
    ok_modules = n_pe == 0 and n_zp == 0
    ok_acc = abs(acc - canon) <= 0.1
    ok = ok_n and ok_modules and ok_acc
    line = (f"  rows={n} (expect {EXPECTED_N[bench_key]}): {'OK' if ok_n else 'FAIL'}  |  "
            f"pe_diag_nonnull={n_pe} z_prior_nonnull={n_zp}: {'OK' if ok_modules else 'FAIL'}  |  "
            f"acc={acc:.2f} vs canon {canon}: {'OK' if ok_acc else 'FAIL'}")
    return ok, line, rows


def row_key_fn(cap_rows, ours_rows):
    """row_idx if BOTH dumps carry it on every row, else the (video_name, question,
    candidates) tuple -- the two dumps must use the same key type or the join is vacuous."""
    if (cap_rows and ours_rows
            and all("row_idx" in r for r in cap_rows)
            and all("row_idx" in r for r in ours_rows)):
        return lambda r: r["row_idx"]
    return lambda r: (r.get("video_name"), r.get("question"), tuple(r.get("candidates") or []))


def paired_counts(cap_rows, ours_rows):
    key = row_key_fn(cap_rows, ours_rows)
    cap_map = {key(r): r for r in cap_rows}
    ours_map = {key(r): r for r in ours_rows}
    common = sorted(set(cap_map) & set(ours_map), key=repr)
    corrected = regressed = unch_correct = unch_wrong = 0
    for k in common:
        c0, c1 = correct(cap_map[k]), correct(ours_map[k])
        if not c0 and c1:
            corrected += 1
        elif c0 and not c1:
            regressed += 1
        elif c0 and c1:
            unch_correct += 1
        else:
            unch_wrong += 1
    extra_keys = sorted(set(ours_map) - set(cap_map), key=repr)
    extra_correct = sum(1 for k in extra_keys if correct(ours_map[k]))
    return {
        "n_common": len(common), "n_cap": len(cap_map), "n_ours": len(ours_map),
        "corrected": corrected, "regressed": regressed,
        "unchanged_correct": unch_correct, "unchanged_wrong": unch_wrong,
        "net": corrected - regressed,
        "n_extra": len(extra_keys), "extra_correct": extra_correct,
    }


def percentile(values, p):
    """Linear-interpolation percentile (numpy 'linear' default) over a plain list."""
    if not values:
        return float("nan")
    s = sorted(values)
    k = (len(s) - 1) * p
    f, c = int(k), min(int(k) + 1, len(s) - 1)
    return s[f] if f == c else s[f] + (s[c] - s[f]) * (k - f)


def frame_stats(ours_rows):
    gated = [r for r in ours_rows if r.get("pe_diag") is not None]
    n_frames = [r["pe_diag"]["n_frames"] for r in gated if r["pe_diag"].get("n_frames") is not None]
    kept_len = [len(r["pe_diag"].get("kept") or []) for r in gated]
    return {
        "n_total": len(ours_rows), "n_gated": len(gated),
        "mean_frames": sum(n_frames) / len(n_frames) if n_frames else float("nan"),
        "median_frames": percentile(n_frames, 0.5),
        "p95_frames": percentile(n_frames, 0.95),
        "mean_kept": sum(kept_len) / len(kept_len) if kept_len else float("nan"),
        "coverage": len(gated) / len(ours_rows) if ours_rows else float("nan"),
    }


def main():
    print("=" * 100)
    print("CAP-450 DUMP VERIFICATION")
    print("=" * 100)
    verified = {}
    for host, host_key, bench, bench_key, cap_path, ours_path, missing_reason in CELLS:
        print(f"\n{host} / {bench}:")
        if cap_path is None:
            print(f"  MISSING -- {missing_reason}")
            continue
        if not os.path.exists(cap_path):
            print(f"  MISSING -- path does not exist: {cap_path}")
            continue
        ok, line, rows = verify_cap450(cap_path, bench_key, host_key)
        print(f"  {cap_path}")
        print(line)
        if ok:
            print("  VERIFIED")
            verified[(host_key, bench_key)] = rows
        else:
            print("  FAILS VERIFICATION -- treated as MISSING, not substituted")

    print("\n" + "=" * 100)
    print("TABLE 1 -- paired change counts, Cap-450 vs Ours (rows joined on row_idx, or on")
    print("(video_name, question, candidates) where Cap-450 predates row_idx)")
    print("=" * 100)
    header = (f"{'Host':<11}{'Bench':<10}{'N(common)':>10}{'corrected':>11}{'regressed':>11}"
              f"{'unch.right':>11}{'unch.wrong':>11}{'net':>6}")
    print(header)
    print("-" * len(header))
    for host, host_key, bench, bench_key, cap_path, ours_path, missing_reason in CELLS:
        if (host_key, bench_key) not in verified:
            print(f"{host:<11}{bench:<10}{'MISSING':>10}")
            continue
        cap_rows = verified[(host_key, bench_key)]
        ours_rows = load_rows(ours_path)
        pc = paired_counts(cap_rows, ours_rows)
        print(f"{host:<11}{bench:<10}{pc['n_common']:>10d}{pc['corrected']:>11d}"
              f"{pc['regressed']:>11d}{pc['unchanged_correct']:>11d}{pc['unchanged_wrong']:>11d}"
              f"{pc['net']:>+6d}")
        if bench_key == "lvb":
            print(f"    LVB caveat: Cap-450 N={pc['n_cap']}, Ours N={pc['n_ours']}; "
                  f"paired on the {pc['n_common']} common row_idx values. "
                  f"Extra Ours-only rows: {pc['n_extra']} ({pc['extra_correct']} correct).")

    print("\n" + "=" * 100)
    print("TABLE 2 -- Module-I selected-frame statistics (\"Ours\" dumps only, rows with non-null pe_diag)")
    print("=" * 100)
    header2 = (f"{'Host':<11}{'Bench':<10}{'gated/total':>13}{'coverage':>10}"
               f"{'mean n_frm':>12}{'median n_frm':>14}{'P95 n_frm':>11}{'mean kept':>11}")
    print(header2)
    print("-" * len(header2))
    for host, host_key, bench, bench_key, cap_path, ours_path, missing_reason in CELLS:
        ours_rows = load_rows(ours_path)
        fs = frame_stats(ours_rows)
        gated_total = f"{fs['n_gated']}/{fs['n_total']}"
        print(f"{host:<11}{bench:<10}{gated_total:>13}"
              f"{fs['coverage']:>10.3f}{fs['mean_frames']:>12.2f}{fs['median_frames']:>14.2f}"
              f"{fs['p95_frames']:>11.2f}{fs['mean_kept']:>11.2f}")


if __name__ == "__main__":
    main()
