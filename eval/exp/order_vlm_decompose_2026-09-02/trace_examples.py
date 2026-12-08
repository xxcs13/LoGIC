"""End-to-end trace of the deployed ordering operator on selected rows, from cached frame embeddings.

Every stage the operator runs — intent test, parse, localization, sort, option match, gate — is recorded
with its real values for the chosen videos. Frame embeddings come from the on-disk index, so no video is
decoded; only the event texts are encoded.

Usage:
    python trace_examples.py --videos order_342.mp4 order_207.mp4
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

import torch

from utils.data import EvalDatasetMLVU
from utils.event_order.decompose import parse_order, is_ordering_question, _events_in_stem, _ORDER_INTENT
from utils.event_order.localize import localize_events
from utils.event_order.aggregate import derived_order, match_candidate, min_separation, kendall_tau
from utils.event_order.gate import order_link, should_override_link

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
RECORDS = os.path.join(OUT_DIR, "..", "o1_partial_order_2026-07-20", "o1_mlvu_records.json")


def pairwise_links(dists, order):
    """P(a before b) for each adjacent pair of the derived order (the values the gate minimises over)."""
    out = []
    for a, b in zip(order[:-1], order[1:]):
        pi, pj = dists[a], dists[b]
        tail = 1.0 - torch.cumsum(pj, 0)
        out.append({"a": a, "b": b, "p": round(float((pi[:-1] * tail[:-1]).sum()), 4)})
    return out


def trace(row, record, stride, model_id):
    q, cands = row["question"], row["candidates"]
    events, perms = parse_order(q, cands)
    _, mode, _ = _events_in_stem(q)
    positions, esim, dists = localize_events(row["video_name"], None, events,
                                             model_id=model_id, stride=stride, return_dists=True)
    order = derived_order(positions)
    grounded = match_candidate(perms, order)
    link = order_link(dists, order)
    holistic = record["holistic"]
    fired = should_override_link(grounded, holistic, link, positions)
    return {
        "video": row["video_name"],
        "family": "index" if mode == "num" else "named",
        "question": q,
        "candidates": cands,
        "letters": row["letters"],
        "gold": row.get("answer"),
        "holistic": holistic,
        "intent_match": _ORDER_INTENT.search(q).group(0) if is_ordering_question(q) else None,
        "events": {str(k): v for k, v in events.items()},
        "orderings": {k: list(v) for k, v in perms.items()},
        "positions": {str(k): v for k, v in positions.items()},
        "esim": round(float(esim), 4),
        "derived_order": list(order),
        "kendall": {k: kendall_tau(v, order) for k, v in perms.items()},
        "grounded": grounded,
        "links": pairwise_links(dists, order),
        "link_min": round(float(link), 4),
        "min_sep": min_separation(positions),
        "fired": bool(fired),
        "final": grounded if fired else holistic,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="+", required=True)
    ap.add_argument("--pe_model", default="PE-Core-L14-336")
    ap.add_argument("--pe_stride", type=int, default=2)
    args = ap.parse_args()

    rows = {r["video_name"]: r for r in EvalDatasetMLVU(data_path="./data/MLVU/MLVU").data
            if r.get("task_type") == "order"}
    records = {r["video"]: r for r in json.load(open(RECORDS))}

    traces = []
    for v in args.videos:
        key = v if v in rows else v.replace(".mp4", "")
        traces.append(trace(rows[key], records[v if v in records else f"{v}.mp4"],
                            args.pe_stride, args.pe_model))
        print(f"[ok] {v}: grounded={traces[-1]['grounded']} link={traces[-1]['link_min']} "
              f"fired={traces[-1]['fired']} gold={traces[-1]['gold']}", flush=True)

    out = os.path.join(OUT_DIR, "traces.json")
    with open(out, "w") as f:
        json.dump(traces, f, ensure_ascii=False, indent=1)
    print(f"[done] {out}")


if __name__ == "__main__":
    main()
