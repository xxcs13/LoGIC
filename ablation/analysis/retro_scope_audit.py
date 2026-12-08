"""0-GPU retro-audit: re-read every deployed retrieval A/B through the out-of-scope control.

A retrieval flag can only reach rows where the PE gate fired. Rows where it did not are a matched
null control drawn from the same two deployments, so whatever they move by is this comparison's own
run-to-run churn (the router's keyword extraction is a VLM forward, so query terms differ slightly
between deployments even at identical settings).

Earlier verdicts were decided on the headline delta alone. This re-reads each of them, splitting the
headline into the part the flag could cause and the part it could not. It does not overturn any KILL
-- none of the arms was positive -- but it says which recorded EFFECT SIZES are attributable and which
are inside their own comparison's noise, which is what decides whether a number may be quoted.

Usage: python ablation/analysis/retro_scope_audit.py
"""
from __future__ import annotations

import json
import os
from math import comb

VMME = "eval/exp/verify_vmme_q25_2026-07-24/qwenvl25_7b/videomme/output.json"
MLVU = "eval/exp/verify_mlvu_q25_2026-07-24/qwenvl25_7b/mlvu/output.json"

ARMS = [
    # (label, reference dump, candidate dump, recorded headline delta)
    ("run-select",              VMME, "eval/exp/runsel_vmme_q25_2026-07-27/qwenvl25_7b/videomme/output.json", -0.30),
    ("row de-hubbing",          VMME, "eval/exp/dehub_vmme_q25_2026-07-28/qwenvl25_7b/videomme/output.json", -0.11),
    ("one-sigma gate",          VMME, "eval/exp/gate1s_vmme_q25_2026-07-28/qwenvl25_7b/videomme/output.json", -0.22),
    ("dilution-onset routing",  VMME, "eval/exp/route_onset_vmme_q25_2026-07-25/qwenvl25_7b/videomme/output.json", -0.48),
    ("raw top-k (no reference)", VMME, "eval/exp/gateabl_videomme_none_q25_2026-07-28/qwenvl25_7b/videomme/output.json", -0.48),
    ("concept-level reference", VMME, "eval/exp/gateabl_videomme_term_q25_2026-07-28/qwenvl25_7b/videomme/output.json", -0.30),
    ("composed granularity",    VMME, "eval/exp/nullgran_videomme_compose_q25_2026-07-29/qwenvl25_7b/videomme/output.json", -0.37),
    ("per-statistic null",      VMME, "eval/exp/adapnull_videomme_q25_2026-07-29/qwenvl25_7b/videomme/output.json", -0.44),
    ("run-select",              MLVU, "eval/exp/runsel_mlvu_q25_2026-07-27/qwenvl25_7b/mlvu/output.json", -0.09),
    ("row de-hubbing",          MLVU, "eval/exp/dehub_mlvu_q25_2026-07-28/qwenvl25_7b/mlvu/output.json", -0.05),
    ("one-sigma gate",          MLVU, "eval/exp/gate1s_mlvu_q25_2026-07-28/qwenvl25_7b/mlvu/output.json", +0.05),
    ("dilution-onset routing",  MLVU, "eval/exp/route_onset_mlvu_q25_2026-07-25/qwenvl25_7b/mlvu/output.json", -0.14),
    ("raw top-k (no reference)", MLVU, "eval/exp/gateabl_mlvu_none_q25_2026-07-29/qwenvl25_7b/mlvu/output.json", -0.05),
    ("frame-level granularity", MLVU, "eval/exp/nullgran_mlvu_frame_q25_2026-07-29/qwenvl25_7b/mlvu/output.json", -0.28),
]


def load(path):
    d = json.load(open(path))
    rows = d.get("output", d) if isinstance(d, dict) else d
    return {r["row_idx"]: r for r in rows if "row_idx" in r}


def ok(r):
    return r.get("pred") == r.get("answer")


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    print(f"{'arm':<26}{'bench':<6}{'headline':>9}{'in-scope':>10}{'out':>8}"
          f"{'out p':>8}{'churn%':>8}  verdict on the effect size")
    print("-" * 104)
    for label, ref_p, cand_p, recorded in ARMS:
        if not os.path.exists(cand_p):
            print(f"{label:<26}{'':<6}   dump missing: {cand_p}")
            continue
        ref, cand = load(ref_p), load(cand_p)
        keys = sorted(set(ref) & set(cand))
        n = len(keys)
        bench = "MLVU" if "mlvu" in ref_p else "VMME"
        ins = [k for k in keys if ref[k].get("pe_diag")]
        out = [k for k in keys if not ref[k].get("pe_diag")]
        head = 100 * (sum(ok(cand[k]) for k in keys) - sum(ok(ref[k]) for k in keys)) / n
        c_in = 100 * (sum(ok(cand[k]) for k in ins) - sum(ok(ref[k]) for k in ins)) / n
        c_out = 100 * (sum(ok(cand[k]) for k in out) - sum(ok(ref[k]) for k in out)) / n
        ob = sum(1 for k in out if ok(ref[k]) and not ok(cand[k]))
        oc = sum(1 for k in out if not ok(ref[k]) and ok(cand[k]))
        churn = 100 * sum(1 for k in out if ref[k].get("pred") != cand[k].get("pred")) / max(1, len(out))
        # The flag's own contribution must dominate the part it cannot have caused.
        verdict = ("attributable" if abs(c_in) >= 2 * abs(c_out)
                   else "NOISE-DOMINATED" if abs(c_out) > abs(c_in)
                   else "mixed")
        print(f"{label:<26}{bench:<6}{head:>+9.2f}{c_in:>+10.2f}{c_out:>+8.2f}"
              f"{mcnemar(ob, oc):>8.3f}{churn:>7.1f}%  {verdict}")
    print("\nheadline = in-scope + out-of-scope, both expressed as pp of the full pool.")
    print("'out' is what rows the flag cannot reach moved by; it is this comparison's own noise.")


if __name__ == "__main__":
    main()
