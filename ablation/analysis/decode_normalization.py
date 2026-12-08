"""Does normalising the logits before contrasting them help? (0 GPU)

Two normalisations are worth separating, because only one of them can change anything.

  log-prob   Convert each vector to a distribution over the option set first:
             log softmax(z_f)[o] - log softmax(z_p)[o] = e[o] - (log Z_f - log Z_p).
             The correction is a single constant shared by all options, so every ranking and every
             difference is unchanged. This is provably a no-op and is included as a control.

  scale      The two vectors come from different forwards -- one multimodal, one text-only -- and
             their logit spreads need not match. If the prior forward is much more spread out than
             the full one, e = z_f - z_p is dominated by -z_p, which is exactly the mechanism that
             makes the contrast favour low-prior options. Dividing each vector by its own spread
             before subtracting removes that asymmetry. This one genuinely reorders options.

  z          scale, plus centring each vector (mean removal). Centring alone shifts all options
             equally within a vector, but the two shifts differ, so combined with scaling it is not
             the same rule as `scale`.

Each is applied inside the deployed decision structure (plausibility set + significance margin), so
what varies is only the quantity being contrasted. Operator-resolved rows excluded.
"""
import json
import os
import statistics
import sys

import torch

sys.path.insert(0, "/share/logic")
os.chdir("/share/logic")

CELLS = [
    ("VideoMME q2.5", "eval/exp/verify_vmme_q25_2026-07-24/qwenvl25_7b/videomme/output.json"),
    ("VideoMME q2vl", "eval/exp/verify_vmme_q2vl_2026-07-24/qwenvl2_7b/videomme/output.json"),
    ("MLVU q2.5",     "eval/exp/verify_mlvu_q25_2026-07-24/qwenvl25_7b/mlvu/output.json"),
    ("MLVU q2vl",     "eval/exp/verify_mlvu_q2vl_2026-07-24/qwenvl2_7b/mlvu/output.json"),
    ("LVB q2.5",      "eval/exp/lvb_q25_mosaic_2026-07-23/qwenvl25_7b/lvb/output.json"),
    ("LVB q2vl",      "eval/exp/lvb_q2vl_mosaic_2026-07-23/qwenvl2_7b/lvb/output.json"),
]


def evidence(zf, zp, mode):
    if mode == "raw":
        return zf - zp
    if mode == "logprob":
        return torch.log_softmax(zf, dim=-1) - torch.log_softmax(zp, dim=-1)
    sf = zf.std(unbiased=False).clamp_min(1e-9)
    sp = zp.std(unbiased=False).clamp_min(1e-9)
    if mode == "scale":
        return zf / sf - zp / sp
    return (zf - zf.mean()) / sf - (zp - zp.mean()) / sp        # "z"


def decide(zf, zp, mode):
    """Deployed decision structure; only the contrasted quantity changes."""
    base = int(zf.argmax())
    sigma = float(zf.std(unbiased=False).clamp_min(1e-9))
    ev = evidence(zf, zp, mode)
    if base == int(zp.argmax()):
        f = torch.softmax(zf, dim=-1)
        plausible = f >= f.mean()
        scored = torch.where(plausible, ev, torch.full_like(ev, float("-inf")))
        cand = int(scored.argmax())
        if cand != base and float(ev[cand] - ev[base]) / sigma > 1.0:
            return cand
        return base
    o = torch.argsort(zf, descending=True)
    t1, t2 = int(o[0]), int(o[1])
    if float(zf[t1] - zf[t2]) / sigma < 1.0 and float(ev[t2]) > float(ev[t1]) and float(ev[t2]) > 0.0:
        return t2
    return base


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


print("Spread of the two forwards (does the asymmetry the 'scale' variant targets exist?)")
print(f"{'cell':15s} {'std(z_full)':>12s} {'std(z_prior)':>13s} {'ratio p/f':>10s} {'ratio>1.5':>10s}")
ratios = {}
for name, path in CELLS:
    rows = load(path)
    if not rows:
        continue
    sf = [float(zf.std(unbiased=False)) for zf, _, _, _ in rows]
    sp = [float(zp.std(unbiased=False)) for _, zp, _, _ in rows]
    rr = [b / max(a, 1e-9) for a, b in zip(sf, sp)]
    ratios[name] = rr
    print(f"{name:15s} {statistics.mean(sf):12.2f} {statistics.mean(sp):13.2f} "
          f"{statistics.median(rr):10.2f} {100*sum(1 for x in rr if x > 1.5)/len(rr):9.0f}%")

MODES = ["raw", "logprob", "scale", "z"]
print(f"\n{'cell':15s} {'N':>6s}" + "".join(f"{m:>11s}" for m in MODES))
print("-" * 76)
store = {}
for name, path in CELLS:
    rows = load(path)
    if not rows:
        continue
    accs = {}
    for m in MODES:
        ok = sum(1 for zf, zp, L, a in rows if L[decide(zf, zp, m)] == a)
        accs[m] = 100.0 * ok / len(rows)
    store[name] = accs
    print(f"{name:15s} {len(rows):6d}" + "".join(f"{accs[m]:10.2f}%" for m in MODES))

print(f"\n{'cell':15s}" + "".join(f"{m+' vs raw':>16s}" for m in MODES[1:]))
for name, a in store.items():
    print(f"{name:15s}" + "".join(f"{a[m]-a['raw']:+15.2f} " for m in MODES[1:]))
four = ["VideoMME q2.5", "VideoMME q2vl", "MLVU q2.5", "MLVU q2vl"]
print("\n4-cell vs the deployed raw contrast (bar: total > 0 and no cell below -0.1):")
for m in MODES[1:]:
    if all(c in store for c in four):
        ds = [store[c][m] - store[c]["raw"] for c in four]
        lvb = [store[c][m] - store[c]["raw"] for c in store if c.startswith("LVB")]
        print(f"  {m:8s} total {sum(ds):+6.2f}  worst {min(ds):+6.2f}  "
              f"LVB {'/'.join(f'{v:+.2f}' for v in lvb):>13s}  -> "
              f"{'PASS' if sum(ds) > 0 and min(ds) >= -0.1 else 'FAIL'}")
