"""Which self-normalization unit should the prior-contrastive decoder use?

Observation that motivates this: the decoder's hit rate tracks whether a TEXT evidence channel is
present, not the benchmark. Recovered/broken among fired rows --
  VideoMME (subtitles fed)  48/35 = 58% right
  MLVU     (no subtitles)   39/42 = 48%
  LVB      (no subtitles)   29/39 = 43%
The prior forward sees neither video nor subtitles, so on VideoMME the evidence term z_full - z_prior
carries a strong, clean text+visual contribution, while elsewhere it is pure-visual and noisy.

That points at the normalizer rather than at a benchmark. The module is called self-normalized, but it
measures the EVIDENCE difference in units of the OPTION-LOGIT spread sigma = std(z_full). Those are
different quantities: the evidence is a difference of two logit vectors and has its own scale, which
shrinks exactly when the evidence is weak. Normalizing a difference by the spread of one of its terms
understates significance when the evidence is strong and overstates it when the evidence is weak --
i.e. it fires most confidently in precisely the regime that is noisiest.

Variants tested (each a distinct mechanism with an a-priori justification, NOT a swept constant; the
1.0 threshold is unchanged throughout):
  base       deployed rule, sigma = std(z_full)
  evsigma    sigma = std(z_full - z_prior), the evidence's own spread
  agree      deployed rule with the uncalibrated disagreement arm disabled
  agree+ev   both

PRE-REGISTERED adoption bar (CLAUDE.md Rule 16): adopt only if the 4-cell total over
{VideoMME, MLVU} x {Qwen2.5-VL, Qwen2-VL} is > 0 AND no cell regresses by more than 0.1pp, AND LVB
improves. Offline re-scoring is triage only -- any winner must be confirmed by a real deployment.
"""
import json, os, sys
import torch

sys.path.insert(0, "/share/logic")
os.chdir("/share/logic")

CELLS = [
    ("VideoMME q2.5", "eval/exp/verify_vmme_q25_2026-07-24/qwenvl25_7b/videomme/output.json", True),
    ("VideoMME q2vl", "eval/exp/verify_vmme_q2vl_2026-07-24/qwenvl2_7b/videomme/output.json", True),
    ("MLVU q2.5",     "eval/exp/verify_mlvu_q25_2026-07-24/qwenvl25_7b/mlvu/output.json", True),
    ("MLVU q2vl",     "eval/exp/verify_mlvu_q2vl_2026-07-24/qwenvl2_7b/mlvu/output.json", True),
    ("LVB q2.5",      "eval/exp/lvb_q25_mosaic_2026-07-23/qwenvl25_7b/lvb/output.json", False),
    ("LVB q2vl",      "eval/exp/lvb_q2vl_mosaic_2026-07-23/qwenvl2_7b/lvb/output.json", False),
]


def decide(zf, zp, ev_sigma=False, agree_only=False):
    base = int(zf.argmax())
    evidence = zf - zp
    sigma = float((evidence if ev_sigma else zf).std(unbiased=False).clamp_min(1e-9))
    f = torch.softmax(zf, dim=-1)
    plausible = f >= f.mean()
    if base == int(zp.argmax()):
        scored = torch.where(plausible, evidence, torch.full_like(evidence, float("-inf")))
        cand = int(scored.argmax())
        if cand != base and float(evidence[cand] - evidence[base]) / sigma > 1.0:
            return cand
        return None
    if agree_only:
        return None
    order = torch.argsort(zf, descending=True)
    t1, t2 = int(order[0]), int(order[1])
    # The runner-up must clear the same plausibility floor as the agreement arm's candidate; the
    # earlier form tested evidence[t2] > 0, an absolute threshold on unnormalised logits.
    if float(zf[t1] - zf[t2]) / sigma < 1.0 and float(evidence[t2]) > float(evidence[t1]) \
            and bool(plausible[t2]):
        return t2
    return None


def load(path):
    if not os.path.exists(path):
        return None
    out = []
    for r in json.load(open(path)):
        if not r.get("z_full") or not r.get("z_prior"):
            continue
        letters = r.get("letters") or [chr(65 + i) for i in range(len(r["z_full"]))]
        out.append((torch.tensor(r["z_full"]), torch.tensor(r["z_prior"]), letters, r["answer"]))
    return out


def run(rows, **kw):
    n = ok = fired = rec = brk = 0
    for zf, zp, letters, ans in rows:
        base = int(zf.argmax())
        d = None if kw.get("off") else decide(zf, zp, kw.get("ev_sigma", False), kw.get("agree_only", False))
        idx = d if d is not None else base
        n += 1
        b_ok = letters[base] == ans if base < len(letters) else False
        d_ok = letters[idx] == ans if idx < len(letters) else False
        ok += d_ok
        if idx != base:
            fired += 1; rec += (d_ok and not b_ok); brk += (b_ok and not d_ok)
    return dict(acc=100.0 * ok / max(1, n), fired=fired, rec=rec, brk=brk, net=rec - brk)


ARMS = [("off", dict(off=True)), ("base", {}), ("evsigma", dict(ev_sigma=True)),
        ("agree", dict(agree_only=True)), ("agree+ev", dict(agree_only=True, ev_sigma=True))]

store = {}
print(f"{'cell':16s}" + "".join(f"{a:>12s}" for a, _ in ARMS))
for name, path, _ in CELLS:
    rows = load(path)
    if not rows:
        print(f"{name:16s}  (dump 不存在)"); continue
    store[name] = {a: run(rows, **kw) for a, kw in ARMS}
    print(f"{name:16s}" + "".join(f"{store[name][a]['acc']:11.2f}%" for a, _ in ARMS))

print(f"\n{'cell':16s}" + "".join(f"{a+' d(base)':>12s}" for a, _ in ARMS[2:]))
for name in store:
    b = store[name]["base"]["acc"]
    print(f"{name:16s}" + "".join(f"{store[name][a]['acc']-b:+11.2f} " for a, _ in ARMS[2:]))

print("\n--- PRE-REGISTERED 4-cell bar (VideoMME/MLVU x q2.5/q2vl) vs deployed 'base' ---")
four = ["VideoMME q2.5", "VideoMME q2vl", "MLVU q2.5", "MLVU q2vl"]
for a, _ in ARMS[2:]:
    if not all(c in store for c in four):
        continue
    ds = [store[c][a]["acc"] - store[c]["base"]["acc"] for c in four]
    lvb = [store[c][a]["acc"] - store[c]["base"]["acc"] for c in store if c.startswith("LVB")]
    worst, tot = min(ds), sum(ds)
    verdict = "PASS" if (tot > 0 and worst >= -0.1 and all(x > 0 for x in lvb)) else "FAIL"
    print(f"  {a:10s} 4-cell total {tot:+6.2f}  worst cell {worst:+6.2f}  "
          f"LVB {'/'.join(f'{x:+.2f}' for x in lvb):>14s}  -> {verdict}")
print("\n(離線重算僅供 triage;任何勝出者都必須用真部署確認 — Rule 16)")
