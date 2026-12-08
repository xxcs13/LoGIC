"""Should the contrast pick the answer, or only decide whether the answer needs picking again? (0 GPU)

Across options, z_full - z_prior is a difference of pointwise mutual informations: it ranks options by
how much the context raised their probability relative to the question alone. That quantity has a well
known bias -- it favours options with a low prior, because a small p(i) leaves more room to rise -- so
using it to CHOOSE the answer promotes options the model itself considers unlikely. The deployed rule
caps that bias with a plausibility floor but still uses the contrast as the selector.

This compares the deployed role assignment against the swapped one:

  deployed    plausibility filters, contrast selects
              cand = argmax over {plausible} of (zf - zp); override if its evidence beats base's by 1 sigma

  roleswap    contrast filters, the model's own belief selects
              if base's own evidence is not significantly positive, take the highest-z_full option
              among those whose evidence IS significantly positive

  interp      neither filters; the prior is only partially removed
              argmax of zf - 0.5*zp   (0.5 = the midpoint, an a-priori constant)

Significance is always one unit of the row's own option-logit spread, as in the deployed rule. No new
constants. Operator-resolved rows are excluded so this measures the decoder.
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


def roleswap(zf, zp):
    """Contrast decides WHETHER to re-pick; the model's own distribution decides WHAT to pick."""
    base = int(zf.argmax())
    ev = zf - zp
    sigma = float(zf.std(unbiased=False).clamp_min(1e-9))
    if float(ev[base]) / sigma > 1.0:              # the context already supports the model's answer
        return base
    supported = [i for i in range(len(zf)) if float(ev[i]) / sigma > 1.0]
    if not supported:                              # the context supports nothing in particular
        return base
    return max(supported, key=lambda i: float(zf[i]))


def interp(zf, zp):
    return int((zf - 0.5 * zp).argmax())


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


def exact_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    lh = n * log(0.5)
    lp = [lgamma(n + 1) - lgamma(i + 1) - lgamma(n - i + 1) + lh for i in range(k + 1)]
    pk = max(lp)
    return min(1.0, 2 * exp(pk + log(sum(exp(x - pk) for x in lp))))


def run(rows, rule):
    n = ok = fired = corrected = harmed = 0
    for zf, zp, letters, ans in rows:
        base = int(zf.argmax())
        if rule == "none":
            idx = base
        elif rule == "deployed":
            d = selfnorm_decide(zf, zp)
            idx = d if d is not None else base
        elif rule == "roleswap":
            idx = roleswap(zf, zp)
        else:
            idx = interp(zf, zp)
        n += 1
        b_ok = letters[base] == ans
        d_ok = letters[idx] == ans
        ok += d_ok
        if idx != base:
            fired += 1
            corrected += (d_ok and not b_ok)
            harmed += (b_ok and not d_ok)
    return dict(acc=100.0 * ok / max(1, n), fired=fired, c=corrected, h=harmed,
                p=exact_p(harmed, corrected))


RULES = ["none", "deployed", "roleswap", "interp"]

print(f"{'cell':15s} {'N':>6s}" + "".join(f"{r:>11s}" for r in RULES) +
      f"{'roleswap C/H':>14s} {'p':>8s}")
print("-" * 100)
store = {}
for name, path in CELLS:
    rows = load(path)
    if not rows:
        print(f"{name:15s} (dump 不存在)")
        continue
    a = {r: run(rows, r) for r in RULES}
    store[name] = a
    print(f"{name:15s} {len(rows):6d}" + "".join(f"{a[r]['acc']:10.2f}%" for r in RULES) +
          f"{str(a['roleswap']['c'])+'/'+str(a['roleswap']['h']):>14s} {a['roleswap']['p']:8.3g}")
print(f"\n{'cell':15s}" + "".join(f"{r+' vs none':>18s}" for r in RULES[1:]))
for name, a in store.items():
    print(f"{name:15s}" + "".join(f"{a[r]['acc']-a['none']['acc']:+17.2f} " for r in RULES[1:]))
four = ["VideoMME q2.5", "VideoMME q2vl", "MLVU q2.5", "MLVU q2vl"]
print("\n4-cell total vs the DEPLOYED rule (adoption bar: total > 0 and no cell below -0.1):")
for r in RULES[2:]:
    if all(c in store for c in four):
        ds = [store[c][r]['acc'] - store[c]['deployed']['acc'] for c in four]
        print(f"  {r:9s} total {sum(ds):+6.2f}  worst {min(ds):+6.2f}  "
              f"-> {'PASS' if sum(ds) > 0 and min(ds) >= -0.1 else 'FAIL'}")
