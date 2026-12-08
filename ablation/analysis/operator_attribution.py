"""Per-operator attribution from deployed dumps (0 GPU).

The cumulative ablation reports one structural step. A reviewer can therefore ask whether that step is
one benchmark-specific rule doing all the work. Every deployed row records which operator supplied the
final answer (`override_by`) and what the holistic answer was before it (`pred_holistic`), so the
decomposition is exact and needs no new runs.

Reported per operator, using the terminology the review asked for:
  Resolved Qs  questions the operator's gate opened on, where it supplied the final answer
  Corrected    a baseline error the operator turned into a correct answer
  Harmed       a correct baseline answer the operator turned into an error
  Overall      (Corrected - Harmed) / pool, i.e. the operator's own contribution to accuracy

Note what this does NOT capture: `order_concentrate` changes which frames the model sees on ordering
questions rather than overriding an answer, so it leaves no `override_by` mark. Its contribution is
the residual between the sum here and the cumulative structural step, and isolating it exactly needs a
deployment.
"""
import collections
import json
import os
import sys

os.chdir("/share/logic")

# (cell, deployed dump, cumulative structural step in pp = this cell's full-stack accuracy minus its
# retrieve+decode rung, both full deployments: eval/exp/final_* minus eval/exp/lad_*_retdec_*. Supplied
# only for the cells whose stack includes order_concentrate, the one member that leaves no override mark;
# None elsewhere, where the step is the override rows alone and a residual line would report nothing but
# run-to-run variation.)
CELLS = [
    ("MLVU q2.5",     "eval/exp/final_mlvu_q25_2026-07-30/qwenvl25_7b/mlvu/output.json", 4.65),
    ("MLVU q2vl",     "eval/exp/final_mlvu_q2vl_2026-07-30/qwenvl2_7b/mlvu/output.json", 5.89),
    ("VideoMME q2.5", "eval/exp/final_videomme_q25_2026-07-30/qwenvl25_7b/videomme/output.json", None),
    ("VideoMME q2vl", "eval/exp/final_videomme_q2vl_2026-07-30/qwenvl2_7b/videomme/output.json", None),
    ("LVB q2.5",      "eval/exp/final_lvb_q25_2026-07-30/qwenvl25_7b/lvb/output.json", None),
    ("LVB q2vl",      "eval/exp/final_lvb_q2vl_2026-07-30/qwenvl2_7b/lvb/output.json", None),
]


def hit(r, key):
    v = r.get(key)
    return bool(v) and (r["answer"] in v or v in r["answer"])


def main():
    print(f"{'cell':15s} {'operator':14s} {'Resolved':>9s} {'Corrected':>10s} {'Harmed':>7s} "
          f"{'Net':>5s} {'Overall':>9s}")
    print("-" * 76)
    for name, path, cumulative in CELLS:
        if not os.path.exists(path):
            print(f"{name:15s} (dump 不存在)")
            continue
        rows = json.load(open(path))
        n = len(rows)
        counts = collections.Counter(str(r.get("override_by")) for r in rows)
        total_net = 0
        for op in sorted(k for k in counts if k != "None"):
            rs = [r for r in rows if str(r.get("override_by")) == op and r.get("pred_holistic")]
            if not rs:
                continue
            corrected = sum(1 for r in rs if hit(r, "pred") and not hit(r, "pred_holistic"))
            harmed = sum(1 for r in rs if not hit(r, "pred") and hit(r, "pred_holistic"))
            net = corrected - harmed
            total_net += net
            print(f"{name:15s} {op:14s} {len(rs):9d} {corrected:10d} {harmed:7d} {net:+5d} "
                  f"{100.0*net/n:+8.2f}pp")
        if cumulative is not None:
            resid = cumulative - 100.0 * total_net / n
            print(f"{name:15s} {'(residual)':14s} {'':9s} {'':10s} {'':7s} {'':5s} {resid:+8.2f}pp"
                  f"   <- frame-routing effect of order_concentrate, no override mark")
        print()


if __name__ == "__main__":
    main()
