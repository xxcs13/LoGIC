#!/usr/bin/env python3
"""Compare the old and corrected recurrence granularity upper bounds on MLVU Count."""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

import torch

sys.path.insert(
    0,
    os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ),
)

from utils.data import EvalDatasetMLVU
from utils.pe_rag.encoder import embed_text
from utils.pe_rag.index import video_frame_embeddings
from utils.recur_count import count_to_letter, event_phrase
from utils.recur_count.segment import _scene_relevance_runs, scene_run_count


def run_variant(row, event_emb, corrected):
    emb, idx = video_frame_embeddings(
        row["video_name"], None, stride=2, model_id="PE-Core-L14-336"
    )
    emb = emb.float()
    E = emb / (emb.norm(dim=-1, keepdim=True) + 1e-6)
    adj = (E[:-1] * E[1:]).sum(-1)
    natural = int((adj < adj.median() - adj.std()).sum())
    if corrected:
        hmax = max(1, natural)
        counts = [
            _scene_relevance_runs(emb, idx, event_emb, h)
            for h in range(1, hmax + 1)
        ]
    else:
        # Reproduce the pre-change scene-budget implementation exactly:
        # g in [3, max(4, natural)] and the helper receives g-1 boundaries.
        gmax = max(4, natural)
        hmax = gmax - 1
        counts = [
            _scene_relevance_runs(emb, idx, event_emb, g - 1)
            for g in range(3, gmax + 1)
        ]
    count = Counter(counts).most_common(1)[0][0]
    letter = count_to_letter(count, row["candidates"])
    return {
        "count": int(count),
        "letter": letter,
        "qualified_boundary_count": natural,
        "hmax": hmax,
        "counts": counts,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    rows = [
        row
        for row in EvalDatasetMLVU("./data/MLVU/MLVU").data
        if row["task_type"] == "count"
    ]
    phrases = [event_phrase(row["question"]) for row in rows]
    event_embs = embed_text(
        phrases, model_id="PE-Core-L14-336", device="cuda"
    )

    records = []
    for row, event_emb in zip(rows, event_embs):
        old = run_variant(row, event_emb, corrected=False)
        new = run_variant(row, event_emb, corrected=True)
        deployed = scene_run_count(
            row["video_name"], None, event_emb,
            stride=2, model_id="PE-Core-L14-336"
        )
        if deployed != new["count"]:
            raise AssertionError(
                f"patched implementation mismatch for {row['video_name']}: "
                f"scene_run_count={deployed}, variant={new['count']}"
            )
        records.append({
            "video_name": row["video_name"],
            "question": row["question"],
            "answer": row["answer"],
            "old": old,
            "new": new,
            "changed": old["letter"] != new["letter"],
            "old_correct": old["letter"] == row["answer"],
            "new_correct": new["letter"] == row["answer"],
        })

    n = len(records)
    old_correct = sum(r["old_correct"] for r in records)
    new_correct = sum(r["new_correct"] for r in records)
    count_changed = sum(r["old"]["count"] != r["new"]["count"] for r in records)
    answer_changed = sum(r["changed"] for r in records)
    old_to_new = Counter((r["old"]["letter"], r["new"]["letter"]) for r in records)
    summary = {
        "n": n,
        "old_correct": old_correct,
        "old_accuracy": old_correct / n if n else None,
        "new_correct": new_correct,
        "new_accuracy": new_correct / n if n else None,
        "delta_correct": new_correct - old_correct,
        "delta_accuracy_points": 100.0 * (new_correct - old_correct) / n if n else None,
        "count_changed": count_changed,
        "answer_changed": answer_changed,
        "B_histogram": dict(sorted(Counter(r["new"]["B"] for r in records).items())),
        "old_to_new_letters": {
            f"{old}->{new}": count for (old, new), count in sorted(old_to_new.items())
        },
    }
    result = {"summary": summary, "changed_rows": [r for r in records if r["changed"]]}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.output:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
