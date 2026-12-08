"""Is the prior-contrastive decoder's premise satisfied on every benchmark?

The decoder's agreement arm exists because "the pick may be prior-driven": when the video-conditioned
argmax coincides with the parametric prior's argmax, the answer might be coming from the language
prior rather than from the video, so the prior is subtracted and the option the video most supports
is promoted. That reasoning presupposes the prior HAS an opinion. Where the prior is flat, there is
no prior-drive to correct, and subtracting it injects noise into the option ranking.

This script (0 GPU) tests that presupposition before proposing any change:
  Step 1  measure prior informativeness per benchmark: the prior's own top-2 margin in units of its
          own spread, which is the same sigma convention the decoder already uses.
  Step 2  validate the offline harness by reproducing each deployment's decoded answer from its
          stashed option logits.
  Step 3  evaluate ONE pre-registered gate (no sweeping): apply the correction only on rows whose
          prior clears one prior-sigma. Reported on every available cell.

Decode is pure logit arithmetic over logits the run already stashed, so the offline result is exact
wherever no downstream operator consumes the corrected answer. Rows whose answer was overridden by an
operator are reported separately, since for those the offline number is an approximation.
"""
import json, os, statistics, sys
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


def prior_margin_sigma(zp):
    """The prior's own top-2 margin in units of the prior's own spread. Large = the prior has a
    definite opinion; near zero = the prior is flat and there is nothing to contrast against."""
    s = float(zp.std(unbiased=False).clamp_min(1e-9))
    o = torch.sort(zp, descending=True).values
    return float(o[0] - o[1]) / s


def correct(letters, idx, answer):
    return letters[idx] == answer if 0 <= idx < len(letters) else False


def load(path):
    if not os.path.exists(path):
        return None
    rows = json.load(open(path))
    out = []
    for r in rows:
        if not r.get("z_full") or not r.get("z_prior"):
            continue
        letters = r.get("letters") or [chr(65 + i) for i in range(len(r["z_full"]))]
        out.append((torch.tensor(r["z_full"]), torch.tensor(r["z_prior"]), letters,
                    r["answer"], r.get("override_by"), r.get("pred")))
    return out


def evaluate(rows, gate=None):
    """gate=None -> the deployed decoder. gate=float -> apply it only when the prior clears `gate`
    prior-sigma; otherwise keep the baseline argmax."""
    n = ok = fired = rec = brk = 0
    for zf, zp, letters, ans, ovr, _ in rows:
        base = int(zf.argmax())
        idx = base
        if gate is None or prior_margin_sigma(zp) > gate:
            d = selfnorm_decide(zf, zp)
            if d is not None:
                idx = d
        n += 1
        b_ok = correct(letters, base, ans)
        d_ok = correct(letters, idx, ans)
        ok += d_ok
        if idx != base:
            fired += 1
            rec += (d_ok and not b_ok)
            brk += (b_ok and not d_ok)
    return dict(n=n, acc=100.0 * ok / max(1, n), fired=fired, rec=rec, brk=brk, net=rec - brk)


def main():
    print("=" * 96)
    print("STEP 1 — prior informativeness (prior top-2 margin / prior sigma)")
    print("=" * 96)
    print(f"{'cell':16s} {'N':>6s} {'mean':>7s} {'median':>7s} {'p25':>7s} {'p75':>7s} "
          f"{'frac<1sigma':>12s} {'agree rate':>11s}")
    store = {}
    for name, path in CELLS:
        rows = load(path)
        if not rows:
            print(f"{name:16s}  (dump 不存在: {path})")
            continue
        store[name] = rows
        m = sorted(prior_margin_sigma(zp) for _, zp, _, _, _, _ in rows)
        agree = sum(1 for zf, zp, _, _, _, _ in rows if int(zf.argmax()) == int(zp.argmax())) / len(rows)
        q = lambda f: m[min(len(m) - 1, int(f * len(m)))]
        print(f"{name:16s} {len(m):6d} {statistics.mean(m):7.3f} {statistics.median(m):7.3f} "
              f"{q(.25):7.3f} {q(.75):7.3f} {100*sum(1 for x in m if x < 1.0)/len(m):11.1f}% "
              f"{100*agree:10.1f}%")

    print()
    print("=" * 96)
    print("STEP 2 — offline harness validation (reproduce each deployment's decoded answer)")
    print("=" * 96)
    for name, rows in store.items():
        agree_rows = [r for r in rows if r[4] is None]     # untouched by any operator
        match = 0
        for zf, zp, letters, ans, ovr, pred in agree_rows:
            d = selfnorm_decide(zf, zp)
            idx = d if d is not None else int(zf.argmax())
            match += (letters[idx] == pred)
        print(f"{name:16s} 非 operator-override 的 row {len(agree_rows):5d}, "
              f"離線重現部署答案 {match}/{len(agree_rows)} ({100*match/max(1,len(agree_rows)):.1f}%)"
              f"   [operator 覆寫 {len(rows)-len(agree_rows)} row]")

    print()
    print("=" * 96)
    print("STEP 3 — PRE-REGISTERED gate: apply the correction only when the prior clears 1 prior-sigma")
    print("(1.0 sigma is the convention the decoder already uses everywhere; no new constant, no sweep)")
    print("=" * 96)
    print(f"{'cell':16s} {'no decode':>10s} {'deployed':>10s} {'gated':>10s} "
          f"{'gated-dep':>10s} {'gated-off':>10s} {'fire dep':>9s} {'fire gate':>10s}")
    for name, rows in store.items():
        off = evaluate([(zf, zp, l, a, o, p) for zf, zp, l, a, o, p in rows], gate=1e9)
        dep = evaluate(rows, gate=None)
        gat = evaluate(rows, gate=1.0)
        print(f"{name:16s} {off['acc']:9.2f}% {dep['acc']:9.2f}% {gat['acc']:9.2f}% "
              f"{gat['acc']-dep['acc']:+9.2f} {gat['acc']-off['acc']:+9.2f} "
              f"{dep['fired']:9d} {gat['fired']:10d}")
    print()
    print(f"{'cell':16s} {'deployed rec/brk/net':>24s} {'gated rec/brk/net':>24s}")
    for name, rows in store.items():
        dep = evaluate(rows, gate=None); gat = evaluate(rows, gate=1.0)
        print(f"{name:16s} {dep['rec']:8d}/{dep['brk']:<6d}{dep['net']:+6d}      "
              f"{gat['rec']:8d}/{gat['brk']:<6d}{gat['net']:+6d}")


if __name__ == "__main__":
    main()
