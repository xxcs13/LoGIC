"""Does the decoder's self-normalization earn its place? (0 GPU)

A reviewer's obvious question about prior-contrastive decoding is whether the machinery is needed at
all: if the point is to remove the language prior, why not simply answer with argmax(z_full - z_prior)?
This compares three rules over the option logits every deployment already stashed:

  none       argmax(z_full)                      no correction
  naive      argmax(z_full - z_prior)            plain contrast: subtract the prior, take the best
  selfnorm   the deployed rule                   contrast, but override only when the evidence gap is
                                                 significant in units of the row's own logit spread

Rows whose answer was supplied by a structural operator are excluded, because on those the decoder is
not the last decision and the comparison would measure the operator instead.
"""
import json
import os
import sys
from math import exp, lgamma, log

import torch

sys.path.insert(0, "/share/logic")
os.chdir("/share/logic")
from utils.decode.selfnorm import selfnorm_decide

CELLS = [
    ("VideoMME q2.5", "eval/exp/verify_vmme_q25_2026-07-24/qwenvl25_7b/videomme/output.json"),
    ("VideoMME q2vl", "eval/exp/verify_vmme_q2vl_2026-07-24/qwenvl2_7b/videomme/output.json"),
    ("MLVU q2.5",     "eval/exp/verify_mlvu_q25_2026-07-24/qwenvl25_7b/mlvu/output.json"),
    ("MLVU q2vl",     "eval/exp/verify_mlvu_q2vl_2026-07-24/qwenvl2_7b/mlvu/output.json"),
    ("LVB q2.5",      "eval/exp/lvb_q25_mosaic_2026-07-23/qwenvl25_7b/lvb/output.json"),
    ("LVB q2vl",      "eval/exp/lvb_q2vl_mosaic_2026-07-23/qwenvl2_7b/lvb/output.json"),
]


def exact_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    lh = n * log(0.5)
    lp = [lgamma(n + 1) - lgamma(i + 1) - lgamma(n - i + 1) + lh for i in range(k + 1)]
    pk = max(lp)
    return min(1.0, 2 * exp(pk + log(sum(exp(x - pk) for x in lp))))


def load(path):
    if not os.path.exists(path):
        return None
    out = []
    for r in json.load(open(path)):
        if not r.get("z_full") or not r.get("z_prior") or r.get("override_by") is not None:
            continue
        letters = r.get("letters") or [chr(65 + i) for i in range(len(r["z_full"]))]
        out.append((torch.tensor(r["z_full"]), torch.tensor(r["z_prior"]), letters, r["answer"]))
    return out


def arm(rows, rule):
    n = ok = fired = corrected = harmed = 0
    for zf, zp, letters, ans in rows:
        base = int(zf.argmax())
        if rule == "none":
            idx = base
        elif rule == "naive":
            idx = int((zf - zp).argmax())
        else:
            d = selfnorm_decide(zf, zp)
            idx = d if d is not None else base
        n += 1
        b_ok = letters[base] == ans
        d_ok = letters[idx] == ans
        ok += d_ok
        if idx != base:
            fired += 1
            corrected += (d_ok and not b_ok)
            harmed += (b_ok and not d_ok)
    return dict(n=n, acc=100.0 * ok / max(1, n), fired=fired,
                corrected=corrected, harmed=harmed, p=exact_p(harmed, corrected))


def main():
    print(f"{'cell':15s} {'N':>6s} {'none':>8s} {'naive':>8s} {'selfnorm':>9s} "
          f"{'naive fired':>12s} {'naive C/H':>11s} {'sn fired':>9s} {'sn C/H':>9s}")
    print("-" * 96)
    for name, path in CELLS:
        rows = load(path)
        if not rows:
            print(f"{name:15s} (dump 不存在)")
            continue
        a0, a1, a2 = arm(rows, "none"), arm(rows, "naive"), arm(rows, "selfnorm")
        print(f"{name:15s} {a0['n']:6d} {a0['acc']:7.2f}% {a1['acc']:7.2f}% {a2['acc']:8.2f}% "
              f"{a1['fired']:12d} {str(a1['corrected'])+'/'+str(a1['harmed']):>11s} "
              f"{a2['fired']:9d} {str(a2['corrected'])+'/'+str(a2['harmed']):>9s}")
    print("\nOperator-resolved rows are excluded so the comparison measures the decoder, not the operators.")


if __name__ == "__main__":
    main()
