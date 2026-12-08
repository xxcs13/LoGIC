"""Cumulative stage ladder from independently deployed runs (0 GPU).

QUESTION
    What does each stage of the stack contribute on the full pool, measured as its own deployment
    rather than as a within-run attribution of the finished system?

METHOD
    Each rung is a separate full deployment of that configuration: `lad_<bench>_uniform_*` (no method
    flags, the 450-frame holistic answer), `lad_<bench>_ret_*` (cross-modal retrieval), `lad_<bench>_
    retdec_*` (retrieval + decode correction) and `final_<bench>_*` (the full stack). Accuracy is
    recomputed here from each dump's own rows with the harness grading rule (logic_rag.py: the answer
    letter and the prediction contain one another), so every rung is scored identically and no rung is
    read from a stored summary. Rows are never joined across rungs; each is a full-pool accuracy.

    A cell whose rung was never deployed prints NA rather than borrowing another generation's run.

Usage: python ablation/analysis/stage_ladder.py
"""
from __future__ import annotations

import glob
import json
import os

os.chdir("/share/logic")

HOST_DIR = {"q25": "qwenvl25_7b", "q2vl": "qwenvl2_7b"}
BENCHMARKS = ["mlvu", "videomme", "lvb"]
RUNGS = [("uniform frames", "lad_{b}_uniform_{h}_*"),
         ("+ cross-modal retrieval", "lad_{b}_ret_{h}_*"),
         ("+ decode correction", "lad_{b}_retdec_{h}_*"),
         ("+ structural operators", "final_{b}_{h}_*")]


def load_rows(path):
    d = json.load(open(path))
    return d["output"] if isinstance(d, dict) and "output" in d else d


def hit(r):
    pred, ans = r.get("pred"), r.get("answer")
    return bool(pred) and bool(ans) and (ans in pred or pred in ans)


def accuracy(bench, host, pattern):
    """Full-pool accuracy of the one deployment matching pattern, or (None, 0) when absent."""
    paths = sorted(glob.glob(f"eval/exp/{pattern.format(b=bench, h=host)}/"
                             f"{HOST_DIR[host]}/{bench}/output.json"))
    if not paths:
        return None, 0
    rows = load_rows(paths[-1])
    return 100.0 * sum(hit(r) for r in rows) / len(rows), len(rows)


def main():
    cells = [(b, h) for b in BENCHMARKS for h in HOST_DIR]
    head = f"{'configuration':<26}" + "".join(f"{b + ' ' + h:>15s}" for b, h in cells)
    print(head)
    print("-" * len(head))
    for label, pattern in RUNGS:
        line = f"{label:<26}"
        for bench, host in cells:
            acc, n = accuracy(bench, host, pattern)
            line += f"{acc:>15.2f}" if acc is not None else f"{'NA':>15s}"
        print(line)
    print()
    for bench, host in cells:
        _, n = accuracy(bench, host, RUNGS[-1][1])
        print(f"{bench} {host}: n={n}")


if __name__ == "__main__":
    main()
