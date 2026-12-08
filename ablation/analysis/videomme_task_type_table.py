"""VideoMME accuracy by the benchmark's 12 task types, across the deployed ablation ladder.

The first column is the frozen VLM answering under THIS harness with every module off (uniform
min(450,N) sampling). It is not the officially published Qwen2.5-VL figure (71.1 on VideoMME with
subtitles): that number is a scalar with no per-row predictions, so it cannot be broken down by task
type, and it also samples frames differently. Using the harness-matched run as the reference is what
makes the delta attributable to the modules rather than to a change of frame budget.

The evaluation dumps do not carry the task type: `utils/data.py` overwrites the release's `task_type`
column with the duration band (short/medium/long), so the 12-way taxonomy has to be joined back from
the release parquet. `row_idx` is the parquet row position and aligns on all 2700 rows.

Emits the console table and a paste-ready LaTeX tabular.

Usage: python ablation/analysis/videomme_task_type_table.py [--latex]
"""
from __future__ import annotations

import json
import os
import sys
from math import comb

PARQUET = "data/VideoMME/videomme/test-00000-of-00001.parquet"

# (column header, dump path). Order is the ladder order.
STAGES = [
    ("Qwen2.5-VL (uniform)", "eval/exp/abl_vmme_base_q25_2026-07-25/qwenvl25_7b/videomme/output.json"),
    ("Ours", "eval/exp/final_videomme_q25_2026-07-30/qwenvl25_7b/videomme/output.json"),
]


def task_types():
    import pandas as pd
    df = pd.read_parquet(PARQUET)
    return [str(t) for t in df["task_type"]]


def load(path):
    d = json.load(open(path))
    rows = d.get("output", d) if isinstance(d, dict) else d
    return {r["row_idx"]: r for r in rows if "row_idx" in r}


def exact_mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def main(emit_latex=False):
    tt = task_types()
    dumps = []
    for name, path in STAGES:
        if not os.path.exists(path):
            print(f"missing dump for {name}: {path}", file=sys.stderr)
            return
        dumps.append((name, load(path)))

    keys = sorted(set.intersection(*[set(d) for _, d in dumps]))
    types = sorted({tt[k] for k in keys if 0 <= k < len(tt)})

    # per type: n, then accuracy at each stage
    table = []
    for t in types:
        ks = [k for k in keys if tt[k] == t]
        accs = [100 * sum(d[k]["pred"] == d[k]["answer"] for k in ks) / len(ks) for _, d in dumps]
        b = sum(1 for k in ks if dumps[0][1][k]["pred"] == dumps[0][1][k]["answer"]
                and dumps[-1][1][k]["pred"] != dumps[-1][1][k]["answer"])
        c = sum(1 for k in ks if dumps[0][1][k]["pred"] != dumps[0][1][k]["answer"]
                and dumps[-1][1][k]["pred"] == dumps[-1][1][k]["answer"])
        table.append((t, len(ks), accs, accs[-1] - accs[0], exact_mcnemar(b, c)))
    ks = keys
    accs = [100 * sum(d[k]["pred"] == d[k]["answer"] for k in ks) / len(ks) for _, d in dumps]
    b = sum(1 for k in ks if dumps[0][1][k]["pred"] == dumps[0][1][k]["answer"]
            and dumps[-1][1][k]["pred"] != dumps[-1][1][k]["answer"])
    c = sum(1 for k in ks if dumps[0][1][k]["pred"] != dumps[0][1][k]["answer"]
            and dumps[-1][1][k]["pred"] == dumps[-1][1][k]["answer"])
    overall = ("All", len(ks), accs, accs[-1] - accs[0], exact_mcnemar(b, c))

    hdr = f"{'task type':<24}{'n':>5}" + "".join(f"{n:>12}" for n, _ in dumps) + f"{'delta':>9}{'p':>8}"
    print(hdr)
    print("-" * len(hdr))
    for t, n, a, d, p in sorted(table, key=lambda r: -r[3]):
        print(f"{t:<24}{n:>5}" + "".join(f"{x:>11.2f}%" for x in a) + f"{d:>+9.2f}{p:>8.3f}")
    print("-" * len(hdr))
    t, n, a, d, p = overall
    print(f"{t:<24}{n:>5}" + "".join(f"{x:>11.2f}%" for x in a) + f"{d:>+9.2f}{p:>8.3f}")

    if emit_latex:
        print("\n% --- paste-ready ---")
        print(r"\begin{tabular}{l r " + "r " * len(dumps) + r"r}")
        print(r"\toprule")
        print(r"Task type & $n$ & " + " & ".join(n for n, _ in dumps) + r" & $\Delta$ \\")
        print(r"\midrule")
        for t, n, a, d, p in sorted(table, key=lambda r: -r[3]):
            cells = " & ".join(f"{x:.1f}" for x in a)
            print(f"{t} & {n} & {cells} & {d:+.1f} \\\\")
        print(r"\midrule")
        t, n, a, d, p = overall
        cells = " & ".join(f"\\textbf{{{x:.1f}}}" for x in a)
        print(f"\\textbf{{{t}}} & {n} & {cells} & \\textbf{{{d:+.1f}}} \\\\")
        print(r"\bottomrule")
        print(r"\end{tabular}")


if __name__ == "__main__":
    main("--latex" in sys.argv)
