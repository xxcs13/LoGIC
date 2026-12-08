"""0-GPU paired A/B between two deployment dumps: overall delta, McNemar, per-type split,
in-scope delta, and fed-frame counts.

Rows are paired on `row_idx`; only rows present in both dumps are used. "In scope" means the PE gate
fired (`pe_diag` non-null) in the reference run -- the only rows a retrieval change can reach.

McNemar is the exact binomial two-sided test on the discordant pairs, which is the right test at the
discordant counts this system produces (typically 10-40).

Usage: python ablation/analysis/paired_ab.py <ref_output.json> <cand_output.json> [ref_label] [cand_label]
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from math import comb


def load(path):
    d = json.load(open(path))
    rows = d.get("output", d) if isinstance(d, dict) else d
    return {r["row_idx"]: r for r in rows if "row_idx" in r}


def correct(r):
    return r.get("pred") == r.get("answer")


def exact_mcnemar(b, c):
    """Two-sided exact binomial p for discordant counts (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def main(ref_path, cand_path, ref_label="reference", cand_label="candidate"):
    ref, cand = load(ref_path), load(cand_path)
    keys = sorted(set(ref) & set(cand))
    if not keys:
        print("no shared row_idx between the two dumps"); return
    print(f"{ref_label}: {len(ref)} rows | {cand_label}: {len(cand)} rows | paired: {len(keys)}")

    rc = sum(correct(ref[k]) for k in keys)
    cc = sum(correct(cand[k]) for k in keys)
    n = len(keys)
    b = sum(1 for k in keys if correct(ref[k]) and not correct(cand[k]))   # ref right, cand wrong
    c = sum(1 for k in keys if not correct(ref[k]) and correct(cand[k]))   # cand right, ref wrong
    p = exact_mcnemar(b, c)
    print(f"\n{ref_label:<28} {100*rc/n:6.2f}%  ({rc}/{n})")
    print(f"{cand_label:<28} {100*cc/n:6.2f}%  ({cc}/{n})")
    print(f"{'delta (cand - ref)':<28} {100*(cc-rc)/n:+6.2f}pp   net rows {cc-rc:+d}")
    print(f"McNemar: b={b} (ref only) c={c} (cand only), exact two-sided p={p:.3f}")

    # A retrieval flag can only reach rows where the PE gate fired. Rows where it did not are a
    # matched null control drawn from the same two deployments: any movement there is run-to-run
    # churn (the router's keyword extraction is a VLM forward, so query terms differ slightly between
    # deployments even at identical settings). Read the in-scope delta as the effect and the
    # out-of-scope delta as this comparison's own noise floor -- a headline delta smaller than the
    # out-of-scope swing is not evidence about the flag.
    scope = [k for k in keys if ref[k].get("pe_diag")]
    out = [k for k in keys if not ref[k].get("pe_diag")]
    for name, sub in (("in scope (gate fired)", scope),
                      ("OUT of scope (flag cannot reach)", out)):
        if not sub:
            continue
        sr = sum(correct(ref[k]) for k in sub); sc = sum(correct(cand[k]) for k in sub)
        sb = sum(1 for k in sub if correct(ref[k]) and not correct(cand[k]))
        scn = sum(1 for k in sub if not correct(ref[k]) and correct(cand[k]))
        churn = sum(1 for k in sub if ref[k].get("pred") != cand[k].get("pred"))
        print(f"\n{name}: {len(sub)} rows  "
              f"{100*sr/len(sub):.2f}% -> {100*sc/len(sub):.2f}%  "
              f"({100*(sc-sr)/len(sub):+.2f}pp, net {sc-sr:+d}, b={sb} c={scn}, "
              f"p={exact_mcnemar(sb,scn):.3f})")
        print(f"    predictions differ on {churn} rows ({100*churn/len(sub):.1f}%)"
              f"   contribution to the headline delta: {100*(sc-sr)/n:+.2f}pp")

    per = defaultdict(lambda: [0, 0, 0])
    for k in keys:
        t = ref[k].get("task_type") or ref[k].get("duration") or "?"
        a = per[t]; a[0] += 1; a[1] += correct(ref[k]); a[2] += correct(cand[k])
    print(f"\n{'type':<18}{'rows':>6}{ref_label[:10]:>12}{cand_label[:10]:>12}{'delta':>9}{'net':>6}")
    for t, a in sorted(per.items(), key=lambda kv: -kv[1][0]):
        rows = a[0]
        print(f"{t:<18}{rows:>6}{100*a[1]/rows:>11.2f}%{100*a[2]/rows:>11.2f}%"
              f"{100*(a[2]-a[1])/rows:>+8.2f}%{a[2]-a[1]:>+6d}")

    for label, src in ((ref_label, ref), (cand_label, cand)):
        f = [r["pe_diag"]["n_frames"] for r in src.values()
             if r.get("pe_diag") and r["pe_diag"].get("n_frames") is not None]
        if f:
            print(f"fed frames {label:<22} mean {sum(f)/len(f):6.2f} over {len(f)} gated rows")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__); sys.exit(1)
    main(*sys.argv[1:5])
