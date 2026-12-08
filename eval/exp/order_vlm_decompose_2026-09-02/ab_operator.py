"""Two-arm run of the ordering operator over the full MLVU order subset.

Both arms execute the deployed operator itself — localise, sort, match, gate — and differ only in where
the decomposition comes from: arm A parses the question with the regex parser, arm B takes the event
list from the host VLM's decompose forward and resolves the option orderings in code. Frame embeddings
come from the on-disk index, and the holistic answers come from the deployed dump, so the two arms are
compared on exactly the rows and answers the deployment produced.

Arm A is checked against the dump's own predictions; a mismatch there means the harness is not
faithful and the comparison is void.

Usage:
    python ab_operator.py --model qwenvl25_7b --dump <path to output.json>
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from hybrid import hybrid_orderings
from utils.data import EvalDatasetMLVU
from utils.event_order.decompose import parse_order
from utils.event_order.localize import localize_events
from utils.event_order.aggregate import derived_order, match_candidate
from utils.event_order.gate import order_link, should_override_link

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def tidy(text):
    """Whitespace collapsed and trailing separator dropped, the normalisation the parser already does."""
    return re.sub(r"\s+", " ", str(text)).strip().rstrip(";.,")


def run_operator(video_name, events, perms, holistic, model_id, stride):
    """The deployed operator's answer for one row, given a decomposition."""
    if not perms:
        return holistic, None
    loc = localize_events(video_name, None, events, model_id=model_id, stride=stride, return_dists=True)
    positions = loc[0]
    if len(positions) < len(events):
        return holistic, None
    order = derived_order(positions)
    grounded = match_candidate(perms, order)
    link = order_link(loc[2], order)
    if should_override_link(grounded, holistic, link, positions):
        return grounded, grounded
    return holistic, None


def mcnemar(a_ok, b_ok):
    """(b, c, two-sided exact p) for the paired arms: b = A right & B wrong, c = A wrong & B right."""
    from math import comb
    b = sum(1 for x, y in zip(a_ok, b_ok) if x and not y)
    c = sum(1 for x, y in zip(a_ok, b_ok) if y and not x)
    n = b + c
    if n == 0:
        return b, c, 1.0
    k = min(b, c)
    tail = sum(comb(n, i) for i in range(k + 1)) / (2 ** n)
    return b, c, min(1.0, 2 * tail)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--pe_model", default="PE-Core-L14-336")
    ap.add_argument("--pe_stride", type=int, default=2)
    args = ap.parse_args()

    dump = {r["video_name"]: r for r in json.load(open(args.dump)) if r.get("task_type") == "order"}
    vlm = {r["video_name"]: r for r in json.load(open(os.path.join(OUT_DIR, f"raw_{args.model}.json")))
           if r["benchmark"] == "mlvu"}
    rows = [r for r in EvalDatasetMLVU(data_path="./data/MLVU/MLVU").data if r.get("task_type") == "order"]

    out, mismatch = [], 0
    for r in rows:
        v = r["video_name"]
        d, raw = dump[v], vlm[v]
        holistic, gold = d["pred_holistic"], d["answer"]

        ev_a, pm_a = parse_order(r["question"], r["candidates"])
        pred_a, fired_a = run_operator(v, ev_a, pm_a, holistic, args.pe_model, args.pe_stride)
        if pred_a != d["pred"]:
            mismatch += 1

        got = raw.get("vlm")
        if isinstance(got, dict) and got.get("is_ordering") and got.get("events"):
            events_b = [tidy(e) for e in got["events"]]
            pm_b_own, _ = hybrid_orderings(events_b, r["candidates"], r["letters"])
            ev_b = {i + 1: e for i, e in enumerate(events_b)} if pm_b_own else None
            pm_b = {k: tuple(x) for k, x in pm_b_own.items()} if pm_b_own else None
        else:
            ev_b, pm_b = None, None
        pred_b, fired_b = run_operator(v, ev_b, pm_b, holistic, args.pe_model, args.pe_stride)

        out.append({"video": v, "gold": gold, "holistic": holistic,
                    "pred_a": pred_a, "pred_b": pred_b,
                    "fired_a": fired_a is not None, "fired_b": fired_b is not None,
                    "decomposed_b": pm_b is not None})

    a_ok = [x["pred_a"] == x["gold"] for x in out]
    b_ok = [x["pred_b"] == x["gold"] for x in out]
    h_ok = [x["holistic"] == x["gold"] for x in out]
    b_, c_, p = mcnemar(a_ok, b_ok)
    n = len(out)

    lines = [
        f"# Ordering operator, regex decomposition vs split decomposition — {args.model}, MLVU order ({n} rows)\n",
        f"| arm | correct | vs holistic | fires |",
        "|---|---|---|---|",
        f"| holistic only | {sum(h_ok)}/{n} | — | — |",
        f"| A · regex parser | {sum(a_ok)}/{n} | {sum(a_ok)-sum(h_ok):+d} | {sum(x['fired_a'] for x in out)} |",
        f"| B · VLM events + code orderings | {sum(b_ok)}/{n} | {sum(b_ok)-sum(h_ok):+d} | {sum(x['fired_b'] for x in out)} |",
        f"\n**B − A = {sum(b_ok)-sum(a_ok):+d} rows** on the order subset "
        f"({100*(sum(b_ok)-sum(a_ok))/2174:+.2f}pp of the full MLVU benchmark).",
        f"\nMcNemar: A right & B wrong = {b_}, A wrong & B right = {c_}, two-sided exact p = {p:.4f}.",
        f"\nArm A reproduces the deployed dump on {n - mismatch}/{n} rows.",
        f"\nRows where B produced no decomposition and fell back to the holistic answer: "
        f"{sum(1 for x in out if not x['decomposed_b'])}.",
    ]
    flips = [x for x in out if x["pred_a"] != x["pred_b"]]
    if flips:
        lines.append(f"\n## The {len(flips)} rows where the arms disagree\n")
        lines.append("| video | gold | holistic | A | B | A fired | B fired |\n|---|---|---|---|---|---|---|")
        for x in flips:
            lines.append(f"| {x['video']} | {x['gold']} | {x['holistic']} | {x['pred_a']} | {x['pred_b']} "
                         f"| {'yes' if x['fired_a'] else 'no'} | {'yes' if x['fired_b'] else 'no'} |")

    report = "\n".join(lines) + "\n"
    with open(os.path.join(OUT_DIR, f"ab_{args.model}.md"), "w") as f:
        f.write(report)
    with open(os.path.join(OUT_DIR, f"ab_rows_{args.model}.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(report)


if __name__ == "__main__":
    main()
