#!/usr/bin/env python
"""FALSIFIER 2, DESIGN #2 (run-START anchor) on the VideoMME Qwen2-VL deployed dump.

Thin wrapper around p4b_runstart.py: reuses its dedup/process/report functions and
parse_order byte-identically (operator inputs -- event parsing, PE profiles, anchors,
gates -- are model-agnostic). Only the dump changes: VideoMME Qwen2-VL deployed output
instead of the Qwen2.5-VL dump p4b_runstart.py loads by default.

Context-only run for the 4-cell adoption view (VideoMME/MLVU x Qwen2.5-VL/Qwen2-VL).
No kill bar applies here -- numbers only.

Run:
  CUDA_VISIBLE_DEVICES="" PE_TEXT_ONLY=1 PYTHONPATH=/share/LoGIC \
    /share/miniconda3/envs/pe/bin/python p4b2_q2vl.py
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("PE_TEXT_ONLY", "1")

import sys
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p4b_runstart import dedup, process, report, parse_order  # noqa: E402

OUT = "eval/exp/p4bc_falsifiers_2026-07-20"
VMME_Q2VL = "eval/exp/videomme_own_baseline_qwen2vl_2026-07-18/qwenvl2_7b/videomme/output.json"


def main():
    vmme = dedup(json.load(open(VMME_Q2VL)))
    vmme_ord = [r for r in vmme if parse_order(r["question"], r["candidates"])[1]]

    recs = process(vmme_ord, "VideoMME-Qwen2VL")
    s = report(recs, "VideoMME-Qwen2VL", None)

    print("\n" + "=" * 72)
    print("F2 DESIGN#2 (run-START anchor) VideoMME Qwen2-VL -- CONTEXT ONLY, no kill bar")
    print(f"  net(recover-break) on fired-under-either rows = {s['net_either']} "
          f"(recover={s['recover_either']} break={s['break_either']})")
    print("=" * 72)

    json.dump(recs, open(os.path.join(OUT, "p4b2_q2vl_records.json"), "w"), indent=1)
    json.dump(dict(videomme_qwen2vl=s),
              open(os.path.join(OUT, "p4b2_q2vl_summary.json"), "w"), indent=1)
    print(f"\n[saved] {OUT}/p4b2_q2vl_*.json")


if __name__ == "__main__":
    main()
