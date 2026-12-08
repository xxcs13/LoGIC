"""Two decode designs that have not been tried: a soft correction, and a rank fusion. (0 GPU)

Everything tested so far is a HARD override: keep the model's answer, or replace it. The gate therefore
has to be right in one shot, and at the deployed operating point it fires on roughly a hundred rows per
benchmark and is right a little over half the time. Two alternatives change the shape of the decision
rather than its threshold.

  soft      Add the evidence to the decision as a signal, at the scale of the decision's own spread:
              z' = z_full + sigma_f * (ev - mean(ev)) / sigma_ev
            The direction comes from the contrast, the magnitude from the row's own geometry. Saying
            "the evidence is worth one unit of decision confidence" is the same convention the deployed
            gate already uses; nothing is tuned, and both scales are measured per row. Shift-invariant.

  borda     Combine the two orderings instead of the two magnitudes: rank options by z_full and by ev,
            and take the smallest rank sum. Ranks are invariant to any monotone rescaling of either
            quantity, so this is immune both to the unnormalised-logit offset and to the scale mismatch
            between the two signals. Zero constants.

  softgate  soft, but only applied where the deployed gate would have fired, so the two ideas can be
            separated: does the benefit come from softening the correction or from applying it more
            widely?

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


def soft(zf, zp):
    ev = zf - zp
    sf = float(zf.std(unbiased=False).clamp_min(1e-9))
    se = float(ev.std(unbiased=False).clamp_min(1e-9))
    return int((zf + sf * (ev - ev.mean()) / se).argmax())


def borda(zf, zp):
    ev = zf - zp
    rf = torch.empty_like(zf); rf[torch.argsort(zf, descending=True)] = torch.arange(len(zf), dtype=zf.dtype)
    re = torch.empty_like(ev); re[torch.argsort(ev, descending=True)] = torch.arange(len(ev), dtype=ev.dtype)
    return int((rf + re).argmin())


def softgate(zf, zp):
    """soft, restricted to the rows the deployed rule would have acted on."""
    if selfnorm_decide(zf, zp) is None:
        return int(zf.argmax())
    return soft(zf, zp)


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
    "none":     lambda zf, zp: int(zf.argmax()),
    "deployed": lambda zf, zp: (lambda d: d if d is not None else int(zf.argmax()))(selfnorm_decide(zf, zp)),
    "soft":     soft,
    "borda":    borda,
    "softgate": softgate,
}

print(f"{'cell':15s} {'N':>6s}" + "".join(f"{r:>11s}" for r in RULES))
print("-" * 92)
store = {}
for name, path in CELLS:
    rows = load(path)
    if not rows:
        print(f"{name:15s} (dump 不存在)"); continue
    accs = {}
    for rn, fn in RULES.items():
        ok = sum(1 for zf, zp, L, a in rows if L[fn(zf, zp)] == a)
        accs[rn] = 100.0 * ok / len(rows)
    store[name] = accs
    print(f"{name:15s} {len(rows):6d}" + "".join(f"{accs[r]:10.2f}%" for r in RULES))

print(f"\n{'cell':15s}" + "".join(f"{r+' vs dep':>16s}" for r in list(RULES)[2:]))
for name, a in store.items():
    print(f"{name:15s}" + "".join(f"{a[r]-a['deployed']:+15.2f} " for r in list(RULES)[2:]))
four = ["VideoMME q2.5", "VideoMME q2vl", "MLVU q2.5", "MLVU q2vl"]
print("\n4-cell vs deployed (bar: total > 0 and no cell below -0.1):")
for r in list(RULES)[2:]:
    if all(c in store for c in four):
        ds = [store[c][r] - store[c]["deployed"] for c in four]
        lvb = [store[c][r] - store[c]["deployed"] for c in store if c.startswith("LVB")]
        print(f"  {r:9s} total {sum(ds):+6.2f}  worst {min(ds):+6.2f}  "
              f"LVB {'/'.join(f'{v:+.2f}' for v in lvb):>13s}  -> "
              f"{'PASS' if sum(ds) > 0 and min(ds) >= -0.1 else 'FAIL'}")
