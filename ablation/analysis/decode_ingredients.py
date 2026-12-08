"""Which ingredient makes prior contrast usable? (0 GPU)

Plain contrast, argmax(z_full - z_prior), is much worse than no correction at all. That is not evidence
that contrasting against the prior is a bad idea -- it is evidence that the plain form does the wrong
thing. It picks the option whose logit rose MOST when the context was added, which systematically
favours options the model considered implausible to begin with, because a low prior leaves more room to
rise. The prior is discarded rather than corrected for.

The deployed rule differs in two independent ways, and this script separates them:
  plausibility  never promote an option the video-conditioned distribution puts below average
  significance  keep the video-conditioned answer unless the evidence gap exceeds one unit of the
                row's own option-logit spread

  A none          argmax(z_full)
  B contrast      argmax(z_full - z_prior)                        neither ingredient
  C +plausible    argmax over plausible options of (z_full-z_prior)   plausibility only
  D +significant  override base only if the evidence gap > 1 sigma     significance only
  E deployed      both, plus the agree/disagree split

Rows are limited to the semantic decision subset shared by the Module II diagnostics. This subset is
defined from the question and options before inference and excludes both supported temporal structures.
"""
import json
import os
import sys

import torch

sys.path.insert(0, "/share/logic")
os.chdir("/share/logic")
from utils.decode.selfnorm import selfnorm_decide
from ablation.analysis.decode_semantic_subset import is_semantic_decision_row

CELLS = [
    ("VideoMME q2.5", "eval/exp/final_videomme_q25_2026-07-30/qwenvl25_7b/videomme/output.json"),
    ("VideoMME q2vl", "eval/exp/final_videomme_q2vl_2026-07-30/qwenvl2_7b/videomme/output.json"),
    ("MLVU q2.5",     "eval/exp/final_mlvu_q25_2026-07-30/qwenvl25_7b/mlvu/output.json"),
    ("MLVU q2vl",     "eval/exp/final_mlvu_q2vl_2026-07-30/qwenvl2_7b/mlvu/output.json"),
    ("LVB q2.5",      "eval/exp/final_lvb_q25_2026-07-30/qwenvl25_7b/lvb/output.json"),
    ("LVB q2vl",      "eval/exp/final_lvb_q2vl_2026-07-30/qwenvl2_7b/lvb/output.json"),
    # third backbone family: the same rule re-scored on its deployment logits, no new deployment
    ("VideoMME llava", "eval/exp/lv_full_videomme_2026-08-07/llava_video/videomme/output.json"),
    ("MLVU llava",     "eval/exp/lv_full_mlvu_2026-08-07/llava_video/mlvu/output.json"),
    ("LVB llava",      "eval/exp/lv_full_lvb_2026-08-07/llava_video/lvb/output.json"),
]


def decide(zf, zp, rule):
    base = int(zf.argmax())
    ev = zf - zp
    if rule == "none":
        return base
    if rule == "contrast":
        return int(ev.argmax())
    f = torch.softmax(zf, dim=-1)
    plausible = f >= f.mean()
    if rule == "plausible":
        scored = torch.where(plausible, ev, torch.full_like(ev, float("-inf")))
        return int(scored.argmax())
    if rule == "significant":
        cand = int(ev.argmax())
        sigma = float(zf.std(unbiased=False).clamp_min(1e-9))
        return cand if (cand != base and float(ev[cand] - ev[base]) / sigma > 1.0) else base
    d = selfnorm_decide(zf, zp)
    return d if d is not None else base


def load(path):
    if not os.path.exists(path):
        return None
    d = json.load(open(path))
    rows = d.get("output", d) if isinstance(d, dict) else d
    out = []
    for r in rows:
        if not is_semantic_decision_row(r):
            continue
        letters = r.get("letters") or [chr(65 + i) for i in range(len(r["z_full"]))]
        out.append((torch.tensor(r["z_full"]), torch.tensor(r["z_prior"]), letters, r["answer"]))
    return out


RULES = ["none", "contrast", "plausible", "significant", "deployed"]


def main():
    print(f"{'cell':15s} {'N':>6s}" + "".join(f"{r:>12s}" for r in RULES))
    print("-" * 90)
    store = {}
    for name, path in CELLS:
        rows = load(path)
        if not rows:
            print(f"{name:15s} (dump 不存在)")
            continue
        accs = {}
        for rule in RULES:
            ok = sum(1 for zf, zp, letters, ans in rows if letters[decide(zf, zp, rule)] == ans)
            accs[rule] = 100.0 * ok / len(rows)
        store[name] = accs
        print(f"{name:15s} {len(rows):6d}" + "".join(f"{accs[r]:11.2f}%" for r in RULES))
    print(f"\n{'cell':15s}" + "".join(f"{r+' vs none':>16s}" for r in RULES[1:]))
    for name, a in store.items():
        print(f"{name:15s}" + "".join(f"{a[r]-a['none']:+15.2f} " for r in RULES[1:]))
    print("\nplausibility alone vs significance alone tells which ingredient carries the correction.")


if __name__ == "__main__":
    main()
