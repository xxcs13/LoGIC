"""Matched-protocol control: pure VLM vs LOGIC on the same questions, same harness (0 GPU).

The headline table compares against published pure-VLM numbers, which is the right primary comparison
but is not a controlled one: the published rows use their authors' frame budgets, prompts and decoding.
This control uses OUR uniform-context deployment as the pure-VLM arm, so both arms see the same
questions under the same settings and the difference is attributable to the modules alone.

Reports, per cell: both accuracies, the difference, and the intuitive paired quantities the review
asked for -- Corrected (a baseline error the system fixed) and Harmed (a correct baseline answer the
system broke) -- plus an exact paired test for the supplementary material.
"""
import json
import os
import sys
from math import exp, lgamma, log

os.chdir("/share/logic")

# (cell, pure-VLM arm = uniform long-video context in our harness, LOGIC arm)
CELLS = [
    ("Qwen2.5-VL  MLVU",
     "eval/exp/mlvu_baseline_q25_2026-07-25/qwenvl25_7b/mlvu/output.json",
     "eval/exp/final_mlvu_q25_2026-07-30/qwenvl25_7b/mlvu/output.json"),
    ("Qwen2.5-VL  VideoMME",
     "eval/exp/abl_vmme_base_q25_2026-07-25/qwenvl25_7b/videomme/output.json",
     "eval/exp/final_videomme_q25_2026-07-30/qwenvl25_7b/videomme/output.json"),
    ("Qwen2.5-VL  LVB",
     "eval/exp/lvb_q25_baseline_2026-07-23/qwenvl25_7b/lvb/output.json",
     "eval/exp/final_lvb_q25_2026-07-30/qwenvl25_7b/lvb/output.json"),
    ("Qwen2-VL    LVB",
     "eval/exp/lvb_q2vl_baseline_2026-07-23/qwenvl2_7b/lvb/output.json",
     "eval/exp/final_lvb_q2vl_2026-07-30/qwenvl2_7b/lvb/output.json"),
]


def hit(r):
    return r["answer"] in r["pred"] or r["pred"] in r["answer"]


def exact_paired_p(b, c):
    """Two-sided exact sign test on the discordant pairs, in log space."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    lh = n * log(0.5)
    lp = [lgamma(n + 1) - lgamma(i + 1) - lgamma(n - i + 1) + lh for i in range(k + 1)]
    pk = max(lp)
    return min(1.0, 2 * exp(pk + log(sum(exp(x - pk) for x in lp))))


def main():
    print(f"{'cell':22s} {'N':>6s} {'pure VLM':>9s} {'LOGIC':>8s} {'gain':>7s} "
          f"{'Corrected':>10s} {'Harmed':>7s} {'net':>5s} {'p':>9s}")
    print("-" * 92)
    for name, base_p, mos_p in CELLS:
        if not (os.path.exists(base_p) and os.path.exists(mos_p)):
            print(f"{name:22s} (dump 不存在)")
            continue
        base = {r["row_idx"]: r for r in json.load(open(base_p))}
        mos = {r["row_idx"]: r for r in json.load(open(mos_p))}
        keys = sorted(set(base) & set(mos))
        n = len(keys)
        ab = sum(hit(base[k]) for k in keys) / n
        am = sum(hit(mos[k]) for k in keys) / n
        corrected = sum(1 for k in keys if hit(mos[k]) and not hit(base[k]))
        harmed = sum(1 for k in keys if hit(base[k]) and not hit(mos[k]))
        print(f"{name:22s} {n:6d} {100*ab:8.2f}% {100*am:7.2f}% {100*(am-ab):+6.2f} "
              f"{corrected:10d} {harmed:7d} {corrected-harmed:+5d} "
              f"{exact_paired_p(harmed, corrected):9.3g}")
    print("\nBoth arms are deployments in this harness on identical questions; the pure-VLM arm is the")
    print("uniform long-video context, so the difference isolates the modules from the frame budget.")


if __name__ == "__main__":
    main()
