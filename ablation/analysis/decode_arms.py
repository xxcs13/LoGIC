"""Arm ablation for the prior-contrastive decoder: agreement arm, disagreement arm, and both.

The decoder applies one requirement -- evidence must outweigh the confidence it overturns -- in two
regimes, split by whether the evidence-free prior already prefers the same option. This measures each
regime alone against the deployed pair, so the split is justified by measurement rather than by
argument.

Both and agreement-only call the deployed rule directly (`utils.decode.selfnorm`). Disagreement-only
is the same rule with the agreement branch suppressed, which has no deployed flag and is written here
as a measurement variant. Scoring uses the same semantic decision subset as `decode_ingredients.py`
and measures accuracy from the saved option logits before structural execution.

Usage: python ablation/analysis/decode_arms.py [--latex]
"""
from __future__ import annotations

import json
import os
import sys

import torch

sys.path.insert(0, "/share/logic")
os.chdir("/share/logic")

from utils.decode.selfnorm import selfnorm_decide
from ablation.analysis.decode_semantic_subset import is_semantic_decision_row

CELLS = [
    ("VideoMME", "Qwen2.5-VL", "eval/exp/final_videomme_q25_2026-07-30/qwenvl25_7b/videomme/output.json"),
    ("VideoMME", "Qwen2-VL", "eval/exp/final_videomme_q2vl_2026-07-30/qwenvl2_7b/videomme/output.json"),
    ("MLVU", "Qwen2.5-VL", "eval/exp/final_mlvu_q25_2026-07-30/qwenvl25_7b/mlvu/output.json"),
    ("MLVU", "Qwen2-VL", "eval/exp/final_mlvu_q2vl_2026-07-30/qwenvl2_7b/mlvu/output.json"),
    ("LVB", "Qwen2.5-VL", "eval/exp/final_lvb_q25_2026-07-30/qwenvl25_7b/lvb/output.json"),
    ("LVB", "Qwen2-VL", "eval/exp/final_lvb_q2vl_2026-07-30/qwenvl2_7b/lvb/output.json"),
]


def disagree_only(zf, zp):
    """The deployed rule with the agreement branch suppressed."""
    base = int(zf.argmax())
    if base == int(zp.argmax()):
        return None
    sigma = float(zf.std(unbiased=False).clamp_min(1e-9))
    evidence = zf - zp
    f = torch.softmax(zf, dim=-1)
    plausible = f >= f.mean()
    order = torch.argsort(zf, descending=True)
    t1, t2 = int(order[0]), int(order[1])
    if float(zf[t1] - zf[t2]) / sigma < 1.0 and float(evidence[t2]) > float(evidence[t1]) \
            and bool(plausible[t2]):
        return t2
    return None


def load(path):
    if not os.path.exists(path):
        return None
    d = json.load(open(path))
    rows = d.get("output", d) if isinstance(d, dict) else d
    return [(torch.tensor(r["z_full"]), torch.tensor(r["z_prior"]),
             r.get("letters") or [chr(65 + i) for i in range(len(r["z_full"]))], r["answer"])
            for r in rows if is_semantic_decision_row(r)]


def score(rows, rule):
    ok = 0
    for zf, zp, letters, ans in rows:
        base = int(zf.argmax())
        d = rule(zf, zp) if rule else None
        i = d if d is not None else base
        ok += (i < len(letters) and letters[i] == ans)
    return 100.0 * ok / max(1, len(rows))


def main(emit_latex=False):
    table = []
    for bench, model, path in CELLS:
        rows = load(path)
        if not rows:
            print(f"missing dump: {path}", file=sys.stderr)
            continue
        agree = score(rows, lambda a, b: selfnorm_decide(a, b, agree_only=True))
        disag = score(rows, disagree_only)
        both = score(rows, selfnorm_decide)
        table.append((bench, model, len(rows), agree, disag, both))

    print(f"{'benchmark':<10}{'model':<12}{'N':>6}{'agreement':>11}{'disagreement':>14}{'both':>9}")
    for b, m, n, a, d, t in table:
        print(f"{b:<10}{m:<12}{n:>6d}{a:>10.2f}%{d:>13.2f}%{t:>8.2f}%")

    if emit_latex:
        print("\n% --- paste-ready ---")
        print(r"\begin{tabular}{@{}llccc@{}}")
        print(r"\toprule")
        print(r"Benchmark & Host LVLM & Agreement & Disagreement & Both \\")
        print(r"\midrule")
        for b, m, _n, a, d, t in table:
            print(f"{b} & {m} & {a:.1f} & {d:.1f} & {t:.1f} \\\\")
        four = [(a, d, t) for b, m, _n, a, d, t in table if b != "LVB"]
        print(r"\midrule")
        print(f"Sum over the four primary cells & & {sum(x[0] for x in four):.1f} & "
              f"{sum(x[1] for x in four):.1f} & \\textbf{{{sum(x[2] for x in four):.1f}}} \\\\")
        print(r"\bottomrule")
        print(r"\end{tabular}")


if __name__ == "__main__":
    main("--latex" in sys.argv)
