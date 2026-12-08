"""Offline estimate: apply the deployed order/recurrence operators to the baseline baseline's own
predictions, reusing the exact replay machinery in ablation/analysis/operator_pipeline_attribution.py.

baseline's `pred` stands in for `pred_holistic` (the pre-operator semantic answer): the order gate takes
the semantic answer as an explicit argument (should_override_link), and the recurrence gate is fully
independent of it, so both replay unchanged regardless of which method produced the semantic answer.

0-GPU: localisation/count depend only on (video, question) and read the prebuilt PE frame-index cache;
CUDA is hidden so no path can touch a shared GPU.
"""
from __future__ import annotations

import functools
import json
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("PE_TEXT_ONLY", "1")

import torch

torch.set_num_threads(2)
sys.path.insert(0, "/share/mosaic")
os.chdir("/share/mosaic")

import utils.event_order.localize as _localize
from utils.pe_rag.encoder import embed_text

_localize.embed_text = functools.partial(_localize.embed_text, device="cpu")

from utils.event_order import (derived_order, localize_events, match_candidate, order_link,
                               parse_order, should_override_link)
from utils.recur_count import count_to_letter, event_phrase, is_recurrence_count, numeric_options, scene_run_count

PE_MODEL, PE_STRIDE = "PE-Core-L14-336", 2
CACHE = f"graphs/pe_index/{PE_MODEL}"

CELLS = [
    ("VideoMME", "Qwen2.5-VL", "eval/baseline/qwenvl25_7b/videomme/output.json"),
    ("VideoMME", "Qwen2-VL",   "eval/baseline/qwenvl2_7b/videomme/output.json"),
    ("MLVU",     "Qwen2.5-VL", "eval/baseline/qwenvl25_7b/mlvu/output.json"),
    ("MLVU",     "Qwen2-VL",   "eval/baseline/qwenvl2_7b/mlvu/output.json"),
    ("LVB",      "Qwen2.5-VL", "eval/baseline/qwenvl25_7b/lvb/output.json"),
    ("LVB",      "Qwen2-VL",   "eval/baseline/qwenvl2_7b/lvb/output.json"),
]

_ORDER_MEMO: dict = {}
_RECUR_MEMO: dict = {}


def hit(pred, answer):
    return bool(pred) and (answer in pred or pred in answer)


def cached_video(video_name):
    return os.path.exists(os.path.join(CACHE, f"{str(video_name).rsplit('.', 1)[0]}.pt"))


def order_stage(row):
    events, orderings = parse_order(row["question"], row["candidates"] or [])
    if not (events and orderings):
        return None
    st = {"parsed": True, "grounded": False, "accepted": False, "letter": None}
    key = (row["video_name"], row["question"])
    if key not in _ORDER_MEMO:
        if not cached_video(row["video_name"]):
            _ORDER_MEMO[key] = None
        else:
            positions, _esim, dists = localize_events(row["video_name"], None, events,
                                                      model_id=PE_MODEL, stride=PE_STRIDE,
                                                      return_dists=True)
            if len(positions) < len(events):
                _ORDER_MEMO[key] = None
            else:
                order = derived_order(positions)
                _ORDER_MEMO[key] = (positions, match_candidate(orderings, order),
                                    order_link(dists, order))
    ground = _ORDER_MEMO[key]
    if ground is None:
        return st
    positions, grounded, link = ground
    st["grounded"] = True
    if should_override_link(grounded, row["pred_holistic"], link, positions):
        st["accepted"], st["letter"] = True, grounded
    return st


def recurrence_stage(row):
    if not (is_recurrence_count(row["question"]) and numeric_options(row["candidates"] or [])):
        return None
    phrase = event_phrase(row["question"])
    st = {"parsed": bool(phrase), "grounded": False, "accepted": False, "letter": None}
    if not st["parsed"]:
        return st
    key = (row["video_name"], row["question"])
    if key not in _RECUR_MEMO:
        if not cached_video(row["video_name"]):
            _RECUR_MEMO[key] = None
        else:
            event_emb = embed_text([phrase], model_id=PE_MODEL, device="cpu")[0]
            _RECUR_MEMO[key] = scene_run_count(row["video_name"], None, event_emb,
                                               stride=PE_STRIDE, model_id=PE_MODEL)
    count = _RECUR_MEMO[key]
    if count is None:
        return st
    st["grounded"] = True
    letter = count_to_letter(count, row["candidates"])
    if letter is not None:
        st["accepted"], st["letter"] = True, letter
    return st


def main():
    print(f"{'Benchmark':10s} {'Host':11s} {'N':>5s} {'baseline acc':>10s} {'+operators':>10s} "
          f"{'net rows':>9s} {'ord elig/acc':>13s} {'rec elig/acc':>13s} {'no-cache rows':>14s}",
          flush=True)
    print("-" * 100, flush=True)
    category_tables = {}
    for bench, host, path in CELLS:
        rows = json.load(open(path))
        n = len(rows)
        no_cache = 0
        base_hits = 0
        new_hits = 0
        ord_elig = ord_acc = rec_elig = rec_acc = 0
        cat = {}  # task_type -> [n, base_hits, new_hits]
        import time
        t0 = time.time()
        for i, row in enumerate(rows):
            if i % 200 == 0:
                print(f"  ... {bench} {host} row {i}/{n} ({time.time()-t0:.0f}s)", flush=True)
            row = dict(row)
            row["pred_holistic"] = row["pred"]  # baseline's own semantic answer stands in
            c = cat.setdefault(row.get("task_type", "?"), [0, 0, 0])
            c[0] += 1
            base_ok = hit(row["pred"], row["answer"])
            base_hits += base_ok
            c[1] += base_ok
            if not cached_video(row["video_name"]):
                no_cache += 1
                new_hits += base_ok
                c[2] += base_ok
                continue
            final = row["pred"]
            ost = order_stage(row)
            if ost is not None:
                ord_elig += 1
                ord_acc += ost["accepted"]
            rst = recurrence_stage(row)
            if rst is not None:
                rec_elig += 1
                rec_acc += rst["accepted"]
            # deployed precedence: recurrence and order fire on disjoint question types in practice;
            # accept whichever stage fired (recurrence checked after order, matching MARK dict order
            # in operator_pipeline_attribution.py's own no-double-fire assumption).
            if ost is not None and ost["accepted"]:
                final = ost["letter"]
            if rst is not None and rst["accepted"]:
                final = rst["letter"]
            new_ok = hit(final, row["answer"])
            new_hits += new_ok
            c[2] += new_ok
        print(f"{bench:10s} {host:11s} {n:5d} {100.0*base_hits/n:9.2f}% {100.0*new_hits/n:9.2f}% "
              f"{new_hits-base_hits:+9d} {ord_elig:5d}/{ord_acc:<6d} {rec_elig:5d}/{rec_acc:<6d} {no_cache:14d}",
              flush=True)
        if bench == "MLVU":
            category_tables[host] = cat

    for host, cat in category_tables.items():
        print(f"\n= MLVU by task_type, {host} =", flush=True)
        print(f"{'task_type':16s} {'n':>5s} {'baseline acc':>10s} {'+operators':>10s}", flush=True)
        overall_n = overall_b = overall_o = 0
        for t, (cn, cb, co) in sorted(cat.items()):
            print(f"{t:16s} {cn:5d} {100.0*cb/cn:9.2f}% {100.0*co/cn:9.2f}%", flush=True)
            overall_n += cn; overall_b += cb; overall_o += co
        print(f"{'overall':16s} {overall_n:5d} {100.0*overall_b/overall_n:9.2f}% "
              f"{100.0*overall_o/overall_n:9.2f}%", flush=True)


if __name__ == "__main__":
    main()
