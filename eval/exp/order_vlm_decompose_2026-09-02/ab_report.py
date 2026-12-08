"""Accuracy table for the deployment A/B of the ordering decomposition.

Reads the four legs, checks arm A against the existing deployed dump, and reports full-benchmark MLVU
accuracy for both arms: the rows outside the order subset are identical between arms by construction,
so each arm's full accuracy is that fixed contribution plus its own score on the order rows.
"""
import json
import os
from math import comb

HERE = os.path.dirname(os.path.abspath(__file__))
AB = os.path.join(HERE, "ab")
N_MLVU = 2174
BASE = {
    "qwenvl25_7b": ("Qwen2.5-VL", "eval/exp/cell4_2026-07-22/mlvu_q25/qwenvl25_7b/mlvu/output.json"),
    "qwenvl2_7b": ("Qwen2-VL", "eval/exp/cell4_2026-07-22/mlvu_q2vl/qwenvl2_7b/mlvu/output.json"),
}
LEGS = {"qwenvl25_7b": ("a_q25", "b_q25"), "qwenvl2_7b": ("a_q2vl", "b_q2vl")}


def load(tag, model):
    p = os.path.join(AB, tag, model, "mlvu", "output.json")
    if not os.path.exists(p):
        return None
    return {r["video_name"]: r for r in json.load(open(p)) if r.get("task_type") == "order"}


def mcnemar(a_ok, b_ok):
    b = sum(1 for x, y in zip(a_ok, b_ok) if x and not y)
    c = sum(1 for x, y in zip(a_ok, b_ok) if y and not x)
    n = b + c
    if n == 0:
        return b, c, 1.0
    tail = sum(comb(n, i) for i in range(min(b, c) + 1)) / (2 ** n)
    return b, c, min(1.0, 2 * tail)


def main():
    lines = ["# Ordering decomposition A/B — full MLVU accuracy\n"]
    table = ["| model | arm | order subset | full MLVU | accuracy | vs current |",
             "|---|---|---|---|---|---|"]
    detail = []

    for model, (label, base_path) in BASE.items():
        dump = {r["video_name"]: r for r in json.load(open(os.path.join("/share/mosaic", base_path)))
                if r.get("task_type") == "order"}
        base_all = json.load(open(os.path.join("/share/mosaic", base_path)))
        fixed = sum(1 for r in base_all if r.get("task_type") != "order" and r["pred"] == r["answer"])

        tag_a, tag_b = LEGS[model]
        A, B = load(tag_a, model), load(tag_b, model)
        if A is None or B is None:
            lines.append(f"\n**{label}: legs incomplete** "
                         f"(A {'ok' if A else 'missing'}, B {'ok' if B else 'missing'})")
            continue

        vids = sorted(set(A) & set(B) & set(dump))
        a_ok = [A[v]["pred"] == A[v]["answer"] for v in vids]
        b_ok = [B[v]["pred"] == B[v]["answer"] for v in vids]
        d_ok = [dump[v]["pred"] == dump[v]["answer"] for v in vids]
        repro = sum(1 for v in vids if A[v]["pred"] == dump[v]["pred"])

        cur_full = fixed + sum(d_ok)
        a_full, b_full = fixed + sum(a_ok), fixed + sum(b_ok)
        table.append(f"| {label} | current deployed | {sum(d_ok)}/{len(vids)} | {cur_full}/{N_MLVU} "
                     f"| {100*cur_full/N_MLVU:.2f}% | — |")
        table.append(f"| {label} | A · regex parser (re-run) | {sum(a_ok)}/{len(vids)} | {a_full}/{N_MLVU} "
                     f"| {100*a_full/N_MLVU:.2f}% | {100*(a_full-cur_full)/N_MLVU:+.2f}pp |")
        table.append(f"| **{label}** | **B · VLM events + code orderings** | **{sum(b_ok)}/{len(vids)}** "
                     f"| **{b_full}/{N_MLVU}** | **{100*b_full/N_MLVU:.2f}%** "
                     f"| **{100*(b_full-cur_full)/N_MLVU:+.2f}pp** |")

        bb, cc, p = mcnemar(a_ok, b_ok)
        fa = sum(1 for v in vids if A[v].get("override_by") == "event_order")
        fb = sum(1 for v in vids if B[v].get("override_by") == "event_order")
        detail.append(
            f"\n## {label}\n"
            f"- **B − A = {sum(b_ok)-sum(a_ok):+d} rows** on the order subset = "
            f"**{100*(sum(b_ok)-sum(a_ok))/N_MLVU:+.2f}pp** of full MLVU\n"
            f"- McNemar A>B {bb}, B>A {cc}, two-sided exact p = {p:.4f}\n"
            f"- event_order overrides: A {fa}, B {fb}\n"
            f"- arm A reproduces the deployed dump on {repro}/{len(vids)} rows"
            + ("" if repro == len(vids) else "  ← **not a clean reproduction**") + "\n")

        flips = [v for v in vids if A[v]["pred"] != B[v]["pred"]]
        if flips:
            detail.append(f"### {len(flips)} rows where the arms differ\n")
            detail.append("| video | gold | A holistic | A | B holistic | B | who gains |\n|---|---|---|---|---|---|---|")
            for v in flips:
                g = A[v]["answer"]
                who = "B" if B[v]["pred"] == g else ("A" if A[v]["pred"] == g else "neither")
                detail.append(f"| {v} | {g} | {A[v].get('pred_holistic')} | {A[v]['pred']} "
                              f"| {B[v].get('pred_holistic')} | {B[v]['pred']} | {who} |")
            detail.append("")

    report = "\n".join(lines + table + detail) + "\n"
    with open(os.path.join(HERE, "ab_report.md"), "w") as f:
        f.write(report)
    print(report)


if __name__ == "__main__":
    main()
