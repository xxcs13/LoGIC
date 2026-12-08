"""Measure the VLM as the ordering-intent gate, against MLVU's own category labels.

MLVU labels every question, so `order` rows are positives and every other category is a negative that
is independent of any regex the project wrote. The regex gate is scored on the same rows for reference.
Negatives are a stratified random sample across the six non-ordering categories, drawn with a fixed
seed rather than chosen by inspection.

Usage:
    python gate_probe.py --model_name qwenvl25_7b --per_category 60
"""
import argparse
import importlib
import json
import os
import random
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from utils.data import EvalDatasetMLVU
from utils.event_order.decompose import is_ordering_question
from utils.event_order.vlm_decompose import build
from utils.mosaic import MODEL_MAP, _parse_decompose
from utils.prompts import ORDER_DECOMPOSE_PROMPT

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def render_options(candidates, letters):
    out = []
    for letter, cand in zip(letters, candidates):
        body = cand.strip()
        if body.startswith(f"{letter}. "):
            body = body[len(letter) + 2:].strip()
        out.append(f"{letter}. {body}")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", default="qwenvl25_7b")
    ap.add_argument("--per_category", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows = EvalDatasetMLVU(data_path="./data/MLVU/MLVU").data
    by_cat = {}
    for r in rows:
        by_cat.setdefault(r.get("task_type"), []).append(r)
    rng = random.Random(args.seed)
    sample = []
    for cat, rs in sorted(by_cat.items()):
        if cat == "order":
            continue
        sample += rng.sample(rs, min(args.per_category, len(rs)))
    print(f"[info] {len(sample)} negative rows across {len(by_cat)-1} non-ordering categories",
          flush=True)

    module_name, model_path = next(v for k, v in MODEL_MAP.items() if k in args.model_name)
    module = importlib.import_module(module_name)
    processor, video_llm, image_processor, _ = module.load_model(model_path)

    out_path = os.path.join(OUT_DIR, f"gate_neg_{args.model_name}.json")
    recs = []
    for n, r in enumerate(sample):
        prompt = ORDER_DECOMPOSE_PROMPT.format(
            question=r["question"], options=render_options(r["candidates"], r["letters"]))
        try:
            response = module.mllm_response(video_llm, processor, image_processor, prompt,
                                            None, None, max_new_tokens=512)
        except Exception as e:
            response = f"__ERROR__ {type(e).__name__}: {e}"
        parsed = None
        try:
            parsed = _parse_decompose(response.replace("```json", "").replace("```", "").strip())
        except Exception:
            pass
        claims = bool(isinstance(parsed, dict) and parsed.get("is_ordering"))
        events, perms = (build(parsed.get("events"), r["candidates"], r["letters"])
                         if claims else (None, None))
        recs.append({"task_type": r.get("task_type"), "video_name": r.get("video_name"),
                     "question": r["question"], "candidates": r["candidates"],
                     "regex_says_ordering": is_ordering_question(r["question"]),
                     "vlm_claims_ordering": claims,
                     "vlm_decomposes": perms is not None,
                     "vlm_events": (parsed or {}).get("events") if claims else None})
        if (n + 1) % 25 == 0:
            print(f"[info] {n+1}/{len(sample)}", flush=True)
            json.dump(recs, open(out_path, "w"), ensure_ascii=False, indent=1)
    json.dump(recs, open(out_path, "w"), ensure_ascii=False, indent=1)
    print(f"[done] {out_path}", flush=True)


if __name__ == "__main__":
    main()
