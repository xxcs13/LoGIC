"""Sensitivity sweep of the order-operator gate's acceptance level (review.md E5).

QUESTION
    The deployed gate (utils/event_order/gate.py: order_link + should_override_link) accepts the
    grounded order only when every adjacent pair's P(before) exceeds 0.5, the a-priori probability
    midpoint. Is 0.5 doing real work, or would a stricter "more decisive than not" bar move the
    result -- and if it would, by how much?

METHOD
    order_link + the grounding it consumes (localize_events, derived_order, match_candidate) do not
    depend on the acceptance level: the weakest-link probability is computed once per eligible row from
    the deployed dump's own `question`/`candidates`/`video_name`/`pred_holistic`, exactly as
    ablation/analysis/operator_pipeline_attribution.py replays it (imported from there: CELLS,
    cached_video, hit, PE_MODEL, PE_STRIDE). Only the acceptance test is swept: accept iff
    grounded_pred is not None, grounded_pred != pred_holistic, link > t, and the localized timestamps
    are strictly ordered (min_separation > 0) -- the exact should_override_link predicate with 0.5
    generalized to t. Every other gate component (grounding, candidate matching, the strict-order
    guard) is exactly as deployed.

FRAMING CONSTRAINT
    This sweep is ROBUSTNESS evidence for the a-priori midpoint 0.5, not a tuning exercise: per
    CLAUDE.md Rule 12 (physical-mapping constants only, zero benchmark-tuned constants), no threshold
    other than 0.5 may be recommended for deployment regardless of its score on this pool. If some
    t > 0.5 scores higher below, that is reported plainly and flagged as what adopting it would be:
    benchmark tuning on this fixed set of dumps, not a justified physical constant.

Usage: python ablation/analysis/order_threshold_sweep.py
"""
from __future__ import annotations

import functools
import json
import os
import sys

# CPU-only replay: hide every device so no code path can allocate on the shared GPU.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("PE_TEXT_ONLY", "1")

import torch

torch.set_num_threads(2)
sys.path.insert(0, "/share/logic")
os.chdir("/share/logic")

import utils.event_order.localize as _localize

_localize.embed_text = functools.partial(_localize.embed_text, device="cpu")

from utils.event_order import (derived_order, localize_events, match_candidate, min_separation,
                               order_link, parse_order)
from ablation.analysis.operator_pipeline_attribution import CELLS, PE_MODEL, PE_STRIDE, cached_video, hit

THRESHOLDS = [0.5, 0.55, 0.6, 0.7, 0.8]

# Calibration reference: operator_pipeline_attribution.py's recomputed-accept / deployment-mark counts
# at the deployed threshold (0.5), one known-unreplayable mark per MLVU cell (video absent from the
# prebuilt PE index).
CALIBRATION = {
    ("MLVU", "Qwen2.5-VL"): (16, 17),
    ("MLVU", "Qwen2-VL"): (48, 49),
    ("VideoMME", "Qwen2.5-VL"): (8, 8),
    ("VideoMME", "Qwen2-VL"): (10, 10),
    ("LVB", "Qwen2.5-VL"): (2, 2),
    ("LVB", "Qwen2-VL"): (2, 2),
}

_GROUND_MEMO: dict = {}   # (video, question) -> (positions, grounded_pred, link) | "ungrounded"; host-independent


def ground_order(row):
    """Parse + localize + aggregate ONCE per row -> (positions, grounded_pred, link), or "ungrounded"
    when the video is absent from the prebuilt PE index or an event fails to localize, or None when the
    row is not order-eligible (parse_order finds no events/orderings). Threshold-independent."""
    events, orderings = parse_order(row["question"], row["candidates"] or [])
    if not (events and orderings):
        return None
    key = (row["video_name"], row["question"])
    if key not in _GROUND_MEMO:
        if not cached_video(row["video_name"]):
            _GROUND_MEMO[key] = "ungrounded"
        else:
            positions, _esim, dists = localize_events(row["video_name"], None, events,
                                                       model_id=PE_MODEL, stride=PE_STRIDE,
                                                       return_dists=True)
            if len(positions) < len(events):
                _GROUND_MEMO[key] = "ungrounded"
            else:
                order = derived_order(positions)
                _GROUND_MEMO[key] = (positions, match_candidate(orderings, order), order_link(dists, order))
    return _GROUND_MEMO[key]


def accept_at(t, ground, holistic_pred):
    """should_override_link's own predicate (utils/event_order/gate.py) with the 0.5 acceptance level
    generalized to `t` -> (accepted, letter). Grounding, candidate matching, and the strict-order guard
    are unchanged from the deployed gate."""
    if ground in (None, "ungrounded"):
        return False, None
    positions, grounded_pred, link = ground
    if grounded_pred is None or grounded_pred == holistic_pred or link <= t:
        return False, None
    if min_separation(positions) <= 0:
        return False, None
    return True, grounded_pred


def load_rows(path):
    return json.load(open(path))


def calibrate(cells):
    """At t=0.5: recomputed-accepted count vs the deployment-mark count, per cell -- must reproduce
    operator_pipeline_attribution.py's numbers before the sweep is trusted."""
    rows_out, all_match = [], True
    for bench, host, path in cells:
        rows = load_rows(path)
        accepted = marked = 0
        for row in rows:
            ground = ground_order(row)
            if ground is None:
                continue
            ok, _ = accept_at(0.5, ground, row["pred_holistic"])
            accepted += ok
            marked += str(row.get("override_by")) == "event_order"
        want_acc, want_chg = CALIBRATION[(bench, host)]
        match = accepted == want_acc and marked == want_chg
        all_match &= match
        rows_out.append((bench, host, accepted, want_acc, marked, want_chg, match))
    return rows_out, all_match


def sweep_cell(rows, thresholds):
    """Per threshold: accepted, changed (== accepted for this operator -- acceptance already requires
    grounded_pred != pred_holistic), fix, regression, final accuracy on the eligible set if accepted
    rows replaced pred_holistic with the grounded letter."""
    eligible_rows = [(row, ground_order(row)) for row in rows]
    eligible_rows = [(row, g) for row, g in eligible_rows if g is not None]
    n_eligible = len(eligible_rows)
    sem_hit = sum(hit(row["pred_holistic"], row["answer"]) for row, _ in eligible_rows)
    out = []
    for t in thresholds:
        m = dict(accepted=0, changed=0, fix=0, regression=0, fin_hit=0)
        for row, ground in eligible_rows:
            ok, letter = accept_at(t, ground, row["pred_holistic"])
            final_pred = letter if ok else row["pred_holistic"]
            m["accepted"] += ok
            changed = ok and letter != row["pred_holistic"]
            m["changed"] += changed
            if changed:
                m["fix"] += hit(letter, row["answer"]) and not hit(row["pred_holistic"], row["answer"])
                m["regression"] += (hit(row["pred_holistic"], row["answer"])
                                     and not hit(letter, row["answer"]))
            m["fin_hit"] += hit(final_pred, row["answer"])
        out.append((t, m))
    return n_eligible, sem_hit, out


def main():
    print("= Calibration against operator_pipeline_attribution.py (deployed t=0.5)\n")
    cal_rows, all_match = calibrate(CELLS)
    head = f"{'Benchmark':10s} {'Host':11s} {'Accepted':>17s} {'Changed(marks)':>17s} {'Match':>6s}"
    print(head)
    print("-" * len(head))
    for bench, host, acc, want_acc, chg, want_chg, match in cal_rows:
        print(f"{bench:10s} {host:11s} {acc:>8d} (want {want_acc:>2d}) {chg:>8d} (want {want_chg:>2d}) "
              f"{'OK' if match else 'MISMATCH':>6s}")
    if not all_match:
        print("\nCalibration MISMATCH -- stopping before the sweep.")
        return
    print("\nCalibration matches. Proceeding to the threshold sweep.\n")

    print("= Order-gate acceptance-threshold sweep (t = every adjacent pair's P(before) > t)\n")
    print("FRAMING: robustness check for the deployed t=0.5; no other t is a deployment candidate "
          "regardless of score (see module docstring).\n")
    head2 = (f"{'Benchmark':10s} {'Host':11s} {'t':>5s} {'Elig':>5s} {'Acc':>4s} {'Chg':>4s} "
             f"{'Fix':>4s} {'Reg':>4s} {'FinalAcc':>9s}  {'Semantic':>9s}")
    print(head2)
    print("-" * len(head2))
    for bench, host, path in CELLS:
        rows = load_rows(path)
        n_eligible, sem_hit, sweep = sweep_cell(rows, THRESHOLDS)
        if n_eligible == 0:
            print(f"{bench:10s} {host:11s}  (no order-eligible question)")
            continue
        sem = 100.0 * sem_hit / n_eligible
        for t, m in sweep:
            fin = 100.0 * m["fin_hit"] / n_eligible
            print(f"{bench:10s} {host:11s} {t:5.2f} {n_eligible:5d} {m['accepted']:4d} {m['changed']:4d} "
                  f"{m['fix']:4d} {m['regression']:4d} {fin:8.2f}% {sem:8.2f}%")


if __name__ == "__main__":
    main()
