"""Coverage survey of the regex order parser (0-GPU, CPU-only, no video decode).

For every VideoMME and MLVU question: apply the ordering-intent gate and the parser, and report
which parse branch supplied the events. Rows that pass the intent gate but fail to parse are the
coverage gap a question-text-only extractor would have to reach; rows that parse are the agreement
set any replacement extractor must reproduce.

Writes rows.json (per-row records) and report.md (aggregate table) next to this script.
"""
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from utils.data import EvalDatasetVideoMME, EvalDatasetMLVU
from utils.event_order.decompose import (
    is_ordering_question, parse_order, _events_in_stem,
    _perms_numeric, _perms_alpha, _perms_circled, _named_mode,
)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def branch_of(question, candidates):
    """Which parse branch supplies the events, mirroring parse_order's own order of attempts."""
    if not is_ordering_question(question):
        return "no_intent"
    letters = [c.strip()[:1] for c in candidates]
    events, mode, letter_to_id = _events_in_stem(question)
    if mode == "num" and _perms_numeric(candidates, letters, len(events)):
        return "stem_num"
    if mode == "alpha" and _perms_alpha(candidates, letters, letter_to_id):
        return "stem_alpha"
    if mode == "circled" and _perms_circled(candidates, letters, len(events)):
        return "stem_circled"
    named_events, named_perms = _named_mode(candidates, letters)
    if named_perms:
        body = named_events[1] if named_events else ""
        return "named_arrow" if "-->" in candidates[0] or "→" in candidates[0] else "named_comma"
    return "intent_no_parse"


def survey(name, rows):
    recs = []
    for r in rows:
        q, cands = r["question"], r["candidates"]
        events, perms = parse_order(q, cands)
        recs.append({
            "benchmark": name,
            "video_name": r.get("video_name"),
            "task_type": r.get("task_type"),
            "question": q,
            "candidates": cands,
            "branch": branch_of(q, cands),
            "fired": bool(perms),
            "n_events": len(events) if events else 0,
            "events": events,
        })
    return recs


def main():
    all_recs = []
    for name, ds in (("videomme", EvalDatasetVideoMME(data_path="./data/VideoMME")),
                     ("mlvu", EvalDatasetMLVU(data_path="./data/MLVU/MLVU"))):
        all_recs += survey(name, ds.data)

    with open(os.path.join(OUT_DIR, "rows.json"), "w") as f:
        json.dump(all_recs, f, ensure_ascii=False, indent=1)

    lines = ["# Regex order-parser coverage (0-GPU)\n"]
    for name in ("videomme", "mlvu"):
        rs = [r for r in all_recs if r["benchmark"] == name]
        intent = [r for r in rs if r["branch"] != "no_intent"]
        fired = [r for r in rs if r["fired"]]
        gap = [r for r in rs if r["branch"] == "intent_no_parse"]
        lines += [
            f"\n## {name}  (total {len(rs)})\n",
            f"- ordering intent: {len(intent)} ({100*len(intent)/len(rs):.2f}%)",
            f"- parser fires:    {len(fired)} ({100*len(fired)/len(rs):.2f}%)",
            f"- intent but no parse (coverage gap): {len(gap)}",
            "\n| branch | rows |\n|---|---|",
        ]
        for b, n in Counter(r["branch"] for r in rs).most_common():
            if b != "no_intent":
                lines.append(f"| {b} | {n} |")
        if gap:
            lines.append("\n### coverage-gap questions (intent yes, parse no)\n")
            for r in gap[:40]:
                lines.append(f"- `{r['question'][:150]}` | opts: {[c[:40] for c in r['candidates']]}")
    with open(os.path.join(OUT_DIR, "report.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines[:40]))


if __name__ == "__main__":
    main()
