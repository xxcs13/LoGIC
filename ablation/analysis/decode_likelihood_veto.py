"""Likelihood as a veto rather than as a selector. (0 GPU)

Across options, e[o] = z_full[o] - z_prior[o] equals log p(context | o) up to a constant, because
p(o|c)/p(o) = p(c|o)/p(c) and p(c) does not depend on the option. So ranking by e is maximum
likelihood: which answer best explains the observed video. The deployed agreement arm uses that
likelihood to CHOOSE the replacement, and inherits maximum likelihood's known behaviour of ignoring
the prior -- which is why it needs a plausibility floor to put some of the prior back.

The alternative role assignment tested here uses the likelihood only to VETO:

    acceptable = { o : max_o' e[o'] - e[o] <= 1 sigma }        likelihood not significantly worse
                                                               than the best available explanation
    answer     = argmax over acceptable of z_full[o]            among those, trust the model

"the context must not significantly disfavour the answer; subject to that, trust the model."

Every comparison is a difference between options, so this is invariant to the unnormalised-logit
offset -- unlike an earlier attempt that thresholded e[base] directly and was ill-posed.

Variants:
  veto         as above, applied on every row
  veto_agree   as above, applied only where the deployed rule acts (full and prior agree)
  veto_plaus   as above, restricted to options the model considers plausible
Operator-resolved rows are excluded so this measures the decoder.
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


def veto(zf, zp, agree_only=False, plaus=False):
    base = int(zf.argmax())
    if agree_only and base != int(zp.argmax()):
        return base
    ev = zf - zp
    sigma = float(zf.std(unbiased=False).clamp_min(1e-9))
    pool = range(len(zf))
    if plaus:
        f = torch.softmax(zf, dim=-1)
        pool = [i for i in pool if float(f[i]) >= float(f.mean())] or list(range(len(zf)))
    emax = max(float(ev[i]) for i in pool)
    acceptable = [i for i in pool if (emax - float(ev[i])) / sigma <= 1.0]
    if not acceptable:
        return base
    return max(acceptable, key=lambda i: float(zf[i]))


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
    k = min(b, c); lh = n * log(0.5)
    lp = [lgamma(n + 1) - lgamma(i + 1) - lgamma(n - i + 1) + lh for i in range(k + 1)]
    pk = max(lp)
    return min(1.0, 2 * exp(pk + log(sum(exp(x - pk) for x in lp))))


RULES = {
    "none":       lambda zf, zp: int(zf.argmax()),
    "deployed":   lambda zf, zp: (lambda d: d if d is not None else int(zf.argmax()))(selfnorm_decide(zf, zp)),
    "veto":       lambda zf, zp: veto(zf, zp),
    "veto_agree": lambda zf, zp: veto(zf, zp, agree_only=True),
    "veto_plaus": lambda zf, zp: veto(zf, zp, plaus=True),
}

print(f"{'cell':15s} {'N':>6s}" + "".join(f"{r:>12s}" for r in RULES))
print("-" * 96)
store = {}
detail = {}
for name, path in CELLS:
    rows = load(path)
    if not rows:
        print(f"{name:15s} (dump 不存在)"); continue
    accs = {}
    for rn, fn in RULES.items():
        ok = c = h = fired = 0
        for zf, zp, L, a in rows:
            b = int(zf.argmax()); idx = fn(zf, zp)
            bo = L[b] == a; do = L[idx] == a
            ok += do
            if idx != b:
                fired += 1; c += (do and not bo); h += (bo and not do)
        accs[rn] = 100.0 * ok / len(rows)
        if rn == "veto_agree":
            detail[name] = (fired, c, h, exact_p(h, c))
    store[name] = accs
    print(f"{name:15s} {len(rows):6d}" + "".join(f"{accs[r]:11.2f}%" for r in RULES))

print(f"\n{'cell':15s}" + "".join(f"{r+' vs dep':>17s}" for r in list(RULES)[2:]))
for name, a in store.items():
    print(f"{name:15s}" + "".join(f"{a[r]-a['deployed']:+16.2f} " for r in list(RULES)[2:]))
four = ["VideoMME q2.5", "VideoMME q2vl", "MLVU q2.5", "MLVU q2vl"]
print("\n4-cell vs deployed (bar: total > 0 and no cell below -0.1):")
for r in list(RULES)[2:]:
    if all(c in store for c in four):
        ds = [store[c][r] - store[c]["deployed"] for c in four]
        lvb = [store[c][r] - store[c]["deployed"] for c in store if c.startswith("LVB")]
        print(f"  {r:11s} total {sum(ds):+6.2f}  worst {min(ds):+6.2f}  "
              f"LVB {'/'.join(f'{v:+.2f}' for v in lvb):>13s}  -> "
              f"{'PASS' if sum(ds) > 0 and min(ds) >= -0.1 else 'FAIL'}")
print(f"\nveto_agree fired / corrected / harmed / p:")
for n, (f, c, h, p) in detail.items():
    print(f"  {n:15s} {f:5d}  {c:4d}/{h:<4d}  p={p:.3g}")
