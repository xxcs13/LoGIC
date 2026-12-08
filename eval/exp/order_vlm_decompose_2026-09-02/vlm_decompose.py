"""Question-text-only event decomposition for ordering questions, via a host-VLM forward.

Runs one text-only VLM forward per ordering-intent row (no video is loaded or fed) and dumps the raw
response next to the regex parser's output for the same row, so agreement can be re-scored offline
without re-running the GPU.

The prompt states the decomposition task abstractly and names no option-formatting convention: the
whole point of the replacement is that the extractor must not encode which notations the evaluation
sets happen to use.

Usage:
    python vlm_decompose.py --model_name qwenvl25_7b --out raw_qwenvl25_7b.json
"""
import argparse
import importlib
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from utils.data import EvalDatasetVideoMME, EvalDatasetMLVU
from utils.event_order.decompose import is_ordering_question, parse_order
from utils.mosaic import MODEL_MAP, _parse_decompose

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

ORDER_DECOMPOSE_PROMPT = """You read a multiple-choice question about a video together with its options,
and report whether it asks for several distinct events to be put into the order in which they happen in
the video, with every option proposing a different order over that same set of events.

When it is such a question, list the events being ordered, then restate each option as the order it
proposes, writing every event out in full and reusing exactly the wording you listed. When it is not,
say so instead.

Work only from the wording in front of you. You know nothing about the video and must not invent events
it might contain: the events and the proposed orders are already written in the question and its options.

Four worked examples follow.

=== Example 1 ===
Question: In what order does the gardener carry out these tasks?
1. Turning the compost heap.
2. Sowing the carrot seeds.
3. Watering the seed trays.
Options:
A. 2, 3, 1
B. 1, 2, 3
C. 3, 1, 2
D. 2, 1, 3
Answer:
{{"is_ordering": true, "events": ["Turning the compost heap", "Sowing the carrot seeds", "Watering the seed trays"], "orderings": {{"A": ["Sowing the carrot seeds", "Watering the seed trays", "Turning the compost heap"], "B": ["Turning the compost heap", "Sowing the carrot seeds", "Watering the seed trays"], "C": ["Watering the seed trays", "Turning the compost heap", "Sowing the carrot seeds"], "D": ["Sowing the carrot seeds", "Turning the compost heap", "Watering the seed trays"]}}}}

=== Example 2 ===
Question: Which option gives the order in which the repairs are carried out?
Options:
A. patching the tyre, then straightening the wheel, then oiling the chain
B. oiling the chain, then patching the tyre, then straightening the wheel
C. straightening the wheel, then oiling the chain, then patching the tyre
D. patching the tyre, then oiling the chain, then straightening the wheel
Answer:
{{"is_ordering": true, "events": ["patching the tyre", "straightening the wheel", "oiling the chain"], "orderings": {{"A": ["patching the tyre", "straightening the wheel", "oiling the chain"], "B": ["oiling the chain", "patching the tyre", "straightening the wheel"], "C": ["straightening the wheel", "oiling the chain", "patching the tyre"], "D": ["patching the tyre", "oiling the chain", "straightening the wheel"]}}}}

=== Example 3 ===
Question: What does the chef do immediately after draining the pasta?
Options:
A. Grates the cheese.
B. Pours in the sauce.
C. Sets the table.
D. Opens a window.
Answer:
{{"is_ordering": false}}

=== Example 4 ===
Question: What is the correct order of the cities the presenter visits?
Options:
A. Lisbon, Porto, Faro
B. Madrid, Seville, Granada
C. Naples, Turin, Bologna
D. Bruges, Ghent, Antwerp
Answer:
{{"is_ordering": false}}

Example 3 is not an ordering question because it asks about one moment rather than a whole order, and
example 4 is not one because the options name four different sets of places rather than rearranging a
single set, so no option can be compared against the others as an order.

Now answer for this question. Respond with JSON and nothing else, in one of these two forms:
{{"is_ordering": true, "events": [...], "orderings": {{"A": [...], "B": [...]}}}}
{{"is_ordering": false}}

=== Your question ===
Question: {question}
Options:
{options}
Answer:
"""


def render_options(candidates, letters):
    """Options as "<letter>. <text>", stripping a letter prefix the source already carries."""
    out = []
    for letter, cand in zip(letters, candidates):
        body = cand.strip()
        if body.startswith(f"{letter}. "):
            body = body[len(letter) + 2:].strip()
        out.append(f"{letter}. {body}")
    return "\n".join(out)


def ordering_rows():
    """Every row of both benchmarks whose question carries ordering intent, with the regex parse."""
    rows = []
    for name, ds in (("videomme", EvalDatasetVideoMME(data_path="./data/VideoMME")),
                     ("mlvu", EvalDatasetMLVU(data_path="./data/MLVU/MLVU"))):
        for i, r in enumerate(ds.data):
            if not is_ordering_question(r["question"]):
                continue
            events, perms = parse_order(r["question"], r["candidates"])
            rows.append({
                "benchmark": name,
                "row_idx": i,
                "video_name": r.get("video_name"),
                "question": r["question"],
                "candidates": r["candidates"],
                "letters": r["letters"],
                "answer": r.get("answer"),
                "regex_events": events,
                "regex_orderings": {k: list(v) for k, v in perms.items()} if perms else None,
                "regex_fired": bool(perms),
            })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", default="qwenvl25_7b")
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    module_name, model_path = next(
        (v for k, v in MODEL_MAP.items() if k in args.model_name))
    module = importlib.import_module(module_name)
    processor, video_llm, image_processor, _ = module.load_model(model_path)

    rows = ordering_rows()
    if args.limit:
        rows = rows[:args.limit]
    print(f"[info] {len(rows)} ordering-intent rows "
          f"(regex fires on {sum(r['regex_fired'] for r in rows)})", flush=True)

    out_path = os.path.join(OUT_DIR, args.out or f"raw_{args.model_name}.json")
    for n, r in enumerate(rows):
        prompt = ORDER_DECOMPOSE_PROMPT.format(
            question=r["question"], options=render_options(r["candidates"], r["letters"]))
        try:
            response = module.mllm_response(video_llm, processor, image_processor, prompt,
                                            None, None, max_new_tokens=512)
        except Exception as e:
            response = f"__ERROR__ {type(e).__name__}: {e}"
        r["raw_response"] = response
        cleaned = response.replace("```json", "").replace("```", "").strip()
        try:
            r["vlm"] = _parse_decompose(cleaned)
        except Exception as e:
            r["vlm"] = None
            r["parse_error"] = f"{type(e).__name__}: {e}"
        if (n + 1) % 25 == 0:
            print(f"[info] {n + 1}/{len(rows)}", flush=True)
            with open(out_path, "w") as f:
                json.dump(rows, f, ensure_ascii=False, indent=1)

    with open(out_path, "w") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    print(f"[done] {out_path}", flush=True)


if __name__ == "__main__":
    main()
