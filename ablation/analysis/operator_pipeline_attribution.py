"""Stage-by-stage attribution of the two temporal operators, per benchmark and host (0 GPU).

QUESTION
    The cumulative ablation reports one structural step and the category table compares the finished
    system against another method. Neither says how many questions each operator's trigger predicate
    opens on, how many survive grounding, how many the gate accepts, and what the accepted decisions
    cost or buy. This script funnels every deployed row through the operators' own code and reports
    that funnel directly.

METHOD
    The deployed dumps store the exact operator inputs (`question`, `candidates`, `video_name`) and the
    exact instrumentation (`pred_holistic` = the answer before the operators, `override_by` = which
    operator replaced it, `pred` = the final answer). Parsing and gating are therefore replayed offline
    from the deployed primitives: the frozen PE frame index is read from its disk cache and the text
    tower runs on CPU, so no stage is re-implemented and no GPU is touched. Localization and the
    scene-run count depend only on (video, question), not on the host LVLM, so both are memoized and
    shared across the two host cells.

DEFINITIONS (one row per benchmark x host x relation)
    Eligible      the operator's trigger predicate fires on the question -- order: parse_order(question,
                  candidates) returns non-empty events; recurrence: is_recurrence_count(question) AND
                  numeric_options(candidates) non-empty.
    Parsed        order: parse_order success (= eligible); recurrence: event_phrase extraction success.
    Grounded      order: localize_events produces the inputs the gate needs; recurrence: PE cache present
                  and scene_run_count computable.
    Accepted      order: the deployed gate (order_link + should_override_link) passes; recurrence:
                  count_to_letter maps the count to a candidate.
    Changed       accepted AND structural letter != pred_holistic.
    Fix           changed AND pred_holistic wrong AND pred right.
    Regression    changed AND pred_holistic right AND pred wrong.
    Semantic acc  accuracy of pred_holistic on eligible rows.
    Final acc     accuracy of pred on eligible rows.

    Changed / Fix / Regression in the main table are read from the deployment marks, which are the exact
    record of what ran. The recomputed accept set is reported against those marks in the calibration
    block (matched / recomputed-only / marks-only), so any replay drift is visible rather than folded
    into the headline counts.

Usage: python ablation/analysis/operator_pipeline_attribution.py
"""
from __future__ import annotations

import functools
import json
import os
import sys

# The analysis is CPU-only and the frame index is prebuilt: hide every device so no code path can
# allocate on a shared GPU, and keep the PE vision tower unloaded.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("PE_TEXT_ONLY", "1")

import torch

torch.set_num_threads(2)
sys.path.insert(0, "/share/logic")
os.chdir("/share/logic")

import utils.event_order.localize as _localize
from utils.pe_rag.encoder import embed_text

# localize_events calls the shared text encoder with its deployed device default; bind that argument to
# CPU. The localization arithmetic itself is the deployed code, unchanged.
_localize.embed_text = functools.partial(_localize.embed_text, device="cpu")

from utils.event_order import (derived_order, localize_events, match_candidate, order_link,
                               parse_order, should_override_link)
from utils.recur_count import (count_to_letter, event_phrase, is_recurrence_count, numeric_options,
                               scene_run_count)

PE_MODEL, PE_STRIDE = "PE-Core-L14-336", 2
CACHE = f"graphs/pe_index/{PE_MODEL}"

CELLS = [
    ("MLVU",     "Qwen2.5-VL", "eval/exp/final_mlvu_q25_2026-07-30/qwenvl25_7b/mlvu/output.json"),
    ("MLVU",     "Qwen2-VL",   "eval/exp/final_mlvu_q2vl_2026-07-30/qwenvl2_7b/mlvu/output.json"),
    ("VideoMME", "Qwen2.5-VL", "eval/exp/final_videomme_q25_2026-07-30/qwenvl25_7b/videomme/output.json"),
    ("VideoMME", "Qwen2-VL",   "eval/exp/final_videomme_q2vl_2026-07-30/qwenvl2_7b/videomme/output.json"),
    ("LVB",      "Qwen2.5-VL", "eval/exp/final_lvb_q25_2026-07-30/qwenvl25_7b/lvb/output.json"),
    ("LVB",      "Qwen2-VL",   "eval/exp/final_lvb_q2vl_2026-07-30/qwenvl2_7b/lvb/output.json"),
]
MARK = {"order": "event_order", "recurrence": "recur_count"}

_ORDER_MEMO: dict = {}      # (video, question) -> grounding result; host-independent
_RECUR_MEMO: dict = {}      # (video, question) -> scene-run count; host-independent


def hit(pred, answer):
    """The harness' answer test: the predicted letter and the gold letter identify each other."""
    return bool(pred) and (answer in pred or pred in answer)


def cached_video(video_name):
    """Whether the prebuilt PE frame index holds this video (offline grounding needs no raw frames)."""
    return os.path.exists(os.path.join(CACHE, f"{str(video_name).rsplit('.', 1)[0]}.pt"))


def order_stage(row):
    """Replay the ordering operator on one row -> stage flags + the structural letter it would supply."""
    events, orderings = parse_order(row["question"], row["candidates"] or [])
    if not (events and orderings):
        return None
    st = {"parsed": True, "grounded": False, "accepted": False, "letter": None}
    key = (row["video_name"], row["question"])
    if key not in _ORDER_MEMO:
        if not cached_video(row["video_name"]):
            _ORDER_MEMO[key] = None                      # no prebuilt index -> not recoverable offline
        else:
            positions, _esim, dists = localize_events(row["video_name"], None, events,
                                                      model_id=PE_MODEL, stride=PE_STRIDE,
                                                      return_dists=True)
            if len(positions) < len(events):             # an event could not be grounded -> abstain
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
    """Replay the recurrence operator on one row -> stage flags + the structural letter it would supply."""
    if not (is_recurrence_count(row["question"]) and numeric_options(row["candidates"] or [])):
        return None
    phrase = event_phrase(row["question"])
    st = {"parsed": bool(phrase), "grounded": False, "accepted": False, "letter": None}
    if not st["parsed"]:
        return st
    key = (row["video_name"], row["question"])
    if key not in _RECUR_MEMO:
        if not cached_video(row["video_name"]):
            _RECUR_MEMO[key] = None                      # no prebuilt index -> not recoverable offline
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


STAGE = {"order": order_stage, "recurrence": recurrence_stage}


def measure(rows, relation):
    """Funnel counts, deployed-mark counts and the mark calibration for one (cell, relation)."""
    m = dict(eligible=0, parsed=0, grounded=0, accepted=0, ungrounded=0,
             changed=0, fix=0, regression=0, sem_hit=0, fin_hit=0,
             rc_changed=0, rc_fix=0, rc_regression=0,
             matched=0, recomputed_only=0, marks_only=0)
    for row in rows:
        st = STAGE[relation](row)
        marked = str(row.get("override_by")) == MARK[relation]
        if st is None:
            if marked:                                   # a mark outside the trigger predicate
                m["marks_only"] += 1
            continue
        m["eligible"] += 1
        m["parsed"] += st["parsed"]
        m["grounded"] += st["grounded"]
        m["accepted"] += st["accepted"]
        # parsed but not grounded: either the video is absent from the prebuilt index (not recoverable
        # offline) or the operator's own grounding abstained
        m["ungrounded"] += (st["parsed"] and not st["grounded"])
        m["sem_hit"] += hit(row["pred_holistic"], row["answer"])
        m["fin_hit"] += hit(row["pred"], row["answer"])
        # deployed: what the run actually changed, from the instrumentation marks
        if marked:
            m["changed"] += 1
            m["fix"] += hit(row["pred"], row["answer"]) and not hit(row["pred_holistic"], row["answer"])
            m["regression"] += hit(row["pred_holistic"], row["answer"]) and not hit(row["pred"], row["answer"])
        # recomputed: what the replayed gate would change, scored with the structural letter
        changed = st["accepted"] and st["letter"] != row["pred_holistic"]
        if changed:
            m["rc_changed"] += 1
            m["rc_fix"] += hit(st["letter"], row["answer"]) and not hit(row["pred_holistic"], row["answer"])
            m["rc_regression"] += hit(row["pred_holistic"], row["answer"]) and not hit(st["letter"], row["answer"])
        m["matched"] += changed and marked
        m["recomputed_only"] += changed and not marked
        m["marks_only"] += marked and not changed
    return m


def sanity_unmarked_rows(rows):
    """Rows carrying no override mark must have final answer == pre-operator answer."""
    return sum(1 for r in rows
               if str(r.get("override_by")) == "None" and r["pred"] != r["pred_holistic"])


def main():
    results, violations = [], []
    for bench, host, path in CELLS:
        if not os.path.exists(path):
            print(f"{bench} {host}: dump missing ({path})")
            continue
        rows = json.load(open(path))
        violations.append((bench, host, len(rows), sanity_unmarked_rows(rows)))
        for relation in ("order", "recurrence"):
            results.append((bench, host, relation, measure(rows, relation)))

    head = (f"{'Benchmark':10s} {'Host':11s} {'Relation':11s} {'Elig':>5s} {'Parsed':>6s} {'Grnd':>5s} "
            f"{'Acc':>4s} {'Chg':>4s} {'Fix':>4s} {'Reg':>4s} {'Semantic':>9s} {'Final':>8s}")
    print("\n= Temporal-operator pipeline attribution "
          "(Changed/Fix/Regression from the deployment marks)\n")
    print(head)
    print("-" * len(head))
    for bench, host, relation, m in results:
        if not m["eligible"]:
            print(f"{bench:10s} {host:11s} {relation:11s} {0:5d}  (no eligible question)")
            continue
        sem = 100.0 * m["sem_hit"] / m["eligible"]
        fin = 100.0 * m["fin_hit"] / m["eligible"]
        print(f"{bench:10s} {host:11s} {relation:11s} {m['eligible']:5d} {m['parsed']:6d} "
              f"{m['grounded']:5d} {m['accepted']:4d} {m['changed']:4d} {m['fix']:4d} "
              f"{m['regression']:4d} {sem:8.2f}% {fin:7.2f}%")

    head2 = (f"{'Benchmark':10s} {'Host':11s} {'Relation':11s} {'Matched':>8s} {'Recomp-only':>12s} "
             f"{'Marks-only':>11s} {'RcChg':>6s} {'RcFix':>6s} {'RcReg':>6s} {'Ungrnd':>7s}")
    print("\n= Calibration of the replayed gate against the deployment marks\n")
    print(head2)
    print("-" * len(head2))
    for bench, host, relation, m in results:
        if not (m["eligible"] or m["marks_only"]):
            continue
        print(f"{bench:10s} {host:11s} {relation:11s} {m['matched']:8d} {m['recomputed_only']:12d} "
              f"{m['marks_only']:11d} {m['rc_changed']:6d} {m['rc_fix']:6d} {m['rc_regression']:6d} "
              f"{m['ungrounded']:7d}")

    print("\n= Sanity check: unmarked rows must satisfy pred == pred_holistic\n")
    for bench, host, n, bad in violations:
        print(f"{bench:10s} {host:11s} rows={n:5d} violations={bad}")


if __name__ == "__main__":
    main()
