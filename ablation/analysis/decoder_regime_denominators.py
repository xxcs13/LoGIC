"""Decoder regime denominators: eligible / overridden / corrected / regressed per (benchmark, host) cell.

Question (paper/cvpr2026/review.md P4): the supplementary reports agreement-only and disagreement-only
decoder accuracy, but not how many questions enter each regime or how the decoder acts on them. This
script recovers those counts from the saved logits without any new deployment.

Method: for every row of the six final deployment dumps that carries both option-letter logit vectors
(z_full = with video+subtitles, z_prior = without), recompute utils.decode.selfnorm.selfnorm_decide(zf,
zp) -- the deployed rule, called with its default both-arm setting, exactly as the dumps were produced.
Rows split into two regimes by whether the video-conditioned argmax agrees with the prior argmax
(argmax z_full == argmax z_prior): agreement vs disagreement. Per (benchmark, host) cell and per regime:
  eligible    rows carrying both logits, in that regime
  overridden  eligible rows where the recomputed rule returns a non-None option index
  corrected   overridden AND pred_base (pre-decode argmax) was wrong AND the recomputed decode is right
  regressed   overridden AND pred_base was right AND the recomputed decode is wrong

Convention: rows with a non-null override_by (a downstream structural operator supplied the row's final
answer, pred) are counted in eligible/overridden but excluded from corrected/regressed attribution --
the operator, not the decoder, owns those rows' final answer.

Calibration (mandatory before reporting): on override_by-null rows the dump already records the
decoder's own outcome as the pred_base -> pred_holistic transition. This script checks, per cell, that
(recomputed rule fires) matches (pred_holistic != pred_base), and that the recomputed decoded letter
equals pred_holistic wherever it fires. The dumps were produced by this same rule, so the two should
agree exactly; any mismatch is reported as a raw count, not hand-adjusted.

Usage: python ablation/analysis/decoder_regime_denominators.py
"""
from __future__ import annotations

import json
import os
import sys

import torch

sys.path.insert(0, "/share/logic")
os.chdir("/share/logic")

from utils.decode.selfnorm import selfnorm_decide

torch.set_num_threads(2)

CELLS = [
    ("VideoMME", "Qwen2.5-VL", "eval/exp/final_videomme_q25_2026-07-30/qwenvl25_7b/videomme/output.json"),
    ("VideoMME", "Qwen2-VL", "eval/exp/final_videomme_q2vl_2026-07-30/qwenvl2_7b/videomme/output.json"),
    ("MLVU", "Qwen2.5-VL", "eval/exp/final_mlvu_q25_2026-07-30/qwenvl25_7b/mlvu/output.json"),
    ("MLVU", "Qwen2-VL", "eval/exp/final_mlvu_q2vl_2026-07-30/qwenvl2_7b/mlvu/output.json"),
    ("LVB", "Qwen2.5-VL", "eval/exp/final_lvb_q25_2026-07-30/qwenvl25_7b/lvb/output.json"),
    ("LVB", "Qwen2-VL", "eval/exp/final_lvb_q2vl_2026-07-30/qwenvl2_7b/lvb/output.json"),
]

REGIMES = ("agreement", "disagreement")


def load(path):
    """Rows carrying both option-letter logit vectors, as (z_full, z_prior, letters, answer, pred_base,
    pred_holistic, override_by) tuples."""
    d = json.load(open(path))
    rows = d.get("output", d) if isinstance(d, dict) else d
    out = []
    for r in rows:
        if r.get("z_full") is None or r.get("z_prior") is None:
            continue
        out.append((
            torch.tensor(r["z_full"], dtype=torch.float32),
            torch.tensor(r["z_prior"], dtype=torch.float32),
            r["letters"],
            r["answer"],
            r["pred_base"],
            r.get("pred_holistic"),
            r.get("override_by"),
        ))
    return out


def analyze(rows):
    """Per-regime eligible/overridden/corrected/regressed counts, plus the override_by-null
    calibration against the dump's own pred_base -> pred_holistic transition."""
    counts = {reg: {"eligible": 0, "overridden": 0, "corrected": 0, "regressed": 0} for reg in REGIMES}
    fire_match, fire_mismatch = 0, 0
    letter_match, letter_mismatch = 0, 0
    checked = 0

    for zf, zp, letters, answer, pred_base, pred_holistic, override_by in rows:
        regime = "agreement" if int(zf.argmax()) == int(zp.argmax()) else "disagreement"
        decoded_idx = selfnorm_decide(zf, zp)
        fired = decoded_idx is not None
        decoded_letter = letters[decoded_idx] if fired else None

        c = counts[regime]
        c["eligible"] += 1
        if fired:
            c["overridden"] += 1
        if override_by is None:
            if fired:
                if pred_base != answer and decoded_letter == answer:
                    c["corrected"] += 1
                elif pred_base == answer and decoded_letter != answer:
                    c["regressed"] += 1

            # calibration: recomputed outcome vs the dump's own recorded pred_base -> pred_holistic
            checked += 1
            observed_fired = pred_holistic != pred_base
            if fired == observed_fired:
                fire_match += 1
            else:
                fire_mismatch += 1
            if fired:
                if decoded_letter == pred_holistic:
                    letter_match += 1
                else:
                    letter_mismatch += 1

    calibration = {
        "checked": checked,
        "fire_match": fire_match,
        "fire_mismatch": fire_mismatch,
        "letter_match": letter_match,
        "letter_mismatch": letter_mismatch,
    }
    return counts, calibration


def main():
    results = []
    for bench, model, path in CELLS:
        if not os.path.exists(path):
            print(f"missing dump: {path}", file=sys.stderr)
            continue
        rows = load(path)
        counts, calibration = analyze(rows)
        results.append((bench, model, counts, calibration))

    header = f"{'cell':<20}{'regime':<13}{'eligible':>9}{'overridden':>11}{'corrected':>10}{'regressed':>10}"
    print(header)
    print("-" * len(header))
    for bench, model, counts, _ in results:
        cell = f"{bench} {model}"
        for reg in REGIMES:
            c = counts[reg]
            print(f"{cell:<20}{reg:<13}{c['eligible']:>9}{c['overridden']:>11}"
                  f"{c['corrected']:>10}{c['regressed']:>10}")

    print()
    print("Convention: rows with override_by set are counted in eligible/overridden but excluded from "
          "corrected/regressed (an operator owns their final answer).")
    print()
    print("Calibration (override_by-null rows only): recomputed rule firing vs observed "
          "pred_base->pred_holistic change; recomputed decoded letter vs pred_holistic where fired.")
    for bench, model, _, cal in results:
        cell = f"{bench} {model}"
        print(f"{cell:<20} checked={cal['checked']:<6} "
              f"fire_match={cal['fire_match']:<6} fire_mismatch={cal['fire_mismatch']:<4} "
              f"letter_match={cal['letter_match']:<6} letter_mismatch={cal['letter_mismatch']}")


if __name__ == "__main__":
    main()
