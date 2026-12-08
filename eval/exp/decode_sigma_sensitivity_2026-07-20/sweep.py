"""0-GPU robustness sweep on the selfnorm decoder's sigma-threshold lambda.

Purpose: ROBUSTNESS check for the paper -- is the deployed a-priori 1-sigma gate
(utils/decode/selfnorm.py:24-42) sitting on a flat region of the lambda axis, or on a
peak/cliff? The deployed gate stays lambda=1 regardless of this analysis; nothing here
is a tuning recommendation.

CPU-only. Read-only on dumps and module code. Writes only inside this directory.

Step 1 (calibration gate): reproduce the prior audit's offline re-scoring of the
deployed decisions from the dumps' stashed z_full/z_prior at lambda=1, using the
*real* selfnorm_decide (utils/decode/selfnorm.py), and require an exact match against
pred_holistic for every row in all three dumps (7570/7570). Stop if not 100%.

Step 2: sweep lambda in {0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0}, replacing BOTH arms'
1.0 thresholds symmetrically with a parametrized reimplementation of the same logic.
For each dump x lambda: n_changed (vs pred_base), fixed, broken, net rows, stage
accuracy (decode output vs gold, scored directly -- no operators re-applied). Also the
agreement-arm-only and disagreement-arm-only net, since which arm a row belongs to is
determined solely by argmax(z_full) vs argmax(z_prior) and does not depend on lambda.
"""
import json
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch

sys.path.insert(0, "/share/LoGIC")
from utils.decode.selfnorm import selfnorm_decide

OUT_DIR = "/share/LoGIC/eval/exp/decode_sigma_sensitivity_2026-07-20"

DUMPS = [
    ("A", "MLVU Q2.5",     "/share/LoGIC/eval/exp/mlvu_own_baseline_2026-07-17/qwenvl25_7b/mlvu/output.json"),
    ("C", "VMME Q2.5",     "/share/LoGIC/eval/exp/videomme_own_baseline_qwen25vl_2026-07-18/qwenvl25_7b/videomme/output.json"),
    ("D", "VMME Q2VL",     "/share/LoGIC/eval/exp/videomme_own_baseline_qwen2vl_2026-07-18/qwenvl2_7b/videomme/output.json"),
]

LAMBDAS = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]


def is_correct(pred_val, answer):
    if not pred_val or not answer:
        return False
    return (answer in pred_val) or (pred_val in answer)


def dedup(rows):
    seen = set()
    out = []
    for r in rows:
        k = (r.get("video_name"), r.get("question"))
        if k in seen:
            continue
        seen.add(k)
        out.append(r)
    return out


def selfnorm_decide_lambda(zf: torch.Tensor, zp: torch.Tensor, lam: float):
    """Same logic as utils/decode/selfnorm.py:selfnorm_decide, with the fixed 1.0
    threshold in both arms replaced by `lam`. Returns (idx_or_None, arm) where arm in
    {"agreement", "disagreement"} is determined independent of lam."""
    base = int(zf.argmax())
    sigma = float(zf.std(unbiased=False).clamp_min(1e-9))
    evidence = zf - zp
    if base == int(zp.argmax()):
        arm = "agreement"
        f = torch.softmax(zf, dim=-1)
        plausible = f >= f.mean()
        scored = torch.where(plausible, evidence, torch.full_like(evidence, float("-inf")))
        cand = int(scored.argmax())
        if cand != base and float(evidence[cand] - evidence[base]) / sigma > lam:
            return cand, arm
        return None, arm
    arm = "disagreement"
    order = torch.argsort(zf, descending=True)
    t1, t2 = int(order[0]), int(order[1])
    if float(zf[t1] - zf[t2]) / sigma < lam and float(evidence[t2]) > float(evidence[t1]) and float(evidence[t2]) > 0.0:
        return t2, arm
    return None, arm


def load_dump(path):
    with open(path) as f:
        raw = json.load(f)
    rows = dedup(raw)
    return rows, len(raw), len(rows)


def calibration_check(all_rows):
    """Step 1: at lambda=1 via the REAL selfnorm_decide (not the parametrized copy),
    reproduce pred_holistic exactly for every row with usable z_full/z_prior."""
    n_match = 0
    n_mismatch = 0
    n_checked = 0
    n_skipped = 0
    mismatches = []
    for name, rows in all_rows:
        for r in rows:
            zf_list, zp_list, letters = r["z_full"], r["z_prior"], r["letters"]
            if zf_list is None or zp_list is None or len(zf_list) != len(letters) or len(zp_list) != len(letters):
                n_skipped += 1
                continue
            zf = torch.tensor(zf_list, dtype=torch.float32)
            zp = torch.tensor(zp_list, dtype=torch.float32)
            idx = selfnorm_decide(zf, zp)
            offline_holistic = letters[idx] if idx is not None else r["pred_base"]
            n_checked += 1
            if offline_holistic == r["pred_holistic"]:
                n_match += 1
            else:
                n_mismatch += 1
                if len(mismatches) < 5:
                    mismatches.append((name, r["video_name"], r["question"][:60]))
    return dict(n_checked=n_checked, n_match=n_match, n_mismatch=n_mismatch, n_skipped=n_skipped, mismatches=mismatches)


def sweep_dump(rows):
    """Precompute per-row tensors/answers once, then for each lambda compute the
    decode-stage table + arm breakdown. Rows with unusable z_full/z_prior fall back to
    pred_base unconditionally (decode cannot fire), matching deployed behavior for
    such rows (no override possible without logits)."""
    N = len(rows)
    pred_base = [r["pred_base"] for r in rows]
    answer = [r["answer"] for r in rows]
    correct_base = [is_correct(pred_base[i], answer[i]) for i in range(N)]

    usable = []
    for r in rows:
        zf_list, zp_list, letters = r["z_full"], r["z_prior"], r["letters"]
        if zf_list is None or zp_list is None or len(zf_list) != len(letters) or len(zp_list) != len(letters):
            usable.append(None)
        else:
            usable.append((torch.tensor(zf_list, dtype=torch.float32), torch.tensor(zp_list, dtype=torch.float32), letters))

    per_lambda = {}
    for lam in LAMBDAS:
        new_pred = [None] * N
        arm = [None] * N
        for i in range(N):
            if usable[i] is None:
                new_pred[i] = pred_base[i]
                arm[i] = None
                continue
            zf, zp, letters = usable[i]
            idx, a = selfnorm_decide_lambda(zf, zp, lam)
            new_pred[i] = letters[idx] if idx is not None else pred_base[i]
            arm[i] = a

        correct_new = [is_correct(new_pred[i], answer[i]) for i in range(N)]
        changed = [new_pred[i] != pred_base[i] for i in range(N)]
        fixed = [(not correct_base[i]) and correct_new[i] for i in range(N)]
        broken = [correct_base[i] and (not correct_new[i]) for i in range(N)]

        n_changed = sum(changed)
        n_fixed = sum(fixed)
        n_broken = sum(broken)
        net = n_fixed - n_broken
        stage_acc = sum(correct_new) / N * 100.0

        def arm_net(target_arm):
            f = sum(1 for i in range(N) if arm[i] == target_arm and fixed[i])
            b = sum(1 for i in range(N) if arm[i] == target_arm and broken[i])
            c = sum(1 for i in range(N) if arm[i] == target_arm and changed[i])
            return dict(n_changed=c, n_fixed=f, n_broken=b, net=f - b)

        per_lambda[lam] = dict(
            n_changed=n_changed, n_fixed=n_fixed, n_broken=n_broken, net=net,
            net_pp=net / N * 100.0, stage_acc=stage_acc,
            agreement=arm_net("agreement"), disagreement=arm_net("disagreement"),
        )
    return dict(N=N, per_lambda=per_lambda)


def main():
    all_rows = []
    dump_meta = {}
    for name, label, path in DUMPS:
        rows, n_raw, n_dedup = load_dump(path)
        all_rows.append((name, rows))
        dump_meta[name] = dict(label=label, n_raw=n_raw, n_dedup=n_dedup)
        print(f"[load] {name} ({label}): n_raw={n_raw} n_dedup={n_dedup}", file=sys.stderr)

    cal = calibration_check(all_rows)
    print(f"[calibration] checked={cal['n_checked']} match={cal['n_match']} mismatch={cal['n_mismatch']} skipped={cal['n_skipped']}", file=sys.stderr)
    if cal["n_mismatch"] != 0:
        print("[calibration] FAILED -- not 100% match. Stopping per instructions.", file=sys.stderr)
        for m in cal["mismatches"]:
            print(f"  mismatch: {m}", file=sys.stderr)
        with open(os.path.join(OUT_DIR, "calibration_FAILED.json"), "w") as f:
            json.dump(cal, f, indent=2)
        sys.exit(1)

    results = {}
    for name, rows in all_rows:
        results[name] = sweep_dump(rows)
        print(f"[sweep] {name} done (N={results[name]['N']})", file=sys.stderr)

    out = dict(calibration=cal, dump_meta=dump_meta,
               results={name: dict(N=r["N"], per_lambda={str(lam): v for lam, v in r["per_lambda"].items()})
                        for name, r in results.items()})
    with open(os.path.join(OUT_DIR, "sweep_results.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"[done] wrote {os.path.join(OUT_DIR, 'sweep_results.json')}", file=sys.stderr)

    # also print a compact summary to stdout
    for name, label, _ in DUMPS:
        r = results[name]
        N = r["N"]
        print(f"\n=== {name} ({label}), N={N} ===")
        print(f"{'lam':>6}{'n_changed':>10}{'fixed':>8}{'broken':>8}{'net':>6}{'net_pp':>9}{'stage_acc':>11}")
        for lam in LAMBDAS:
            d = r["per_lambda"][lam]
            print(f"{lam:>6}{d['n_changed']:>10}{d['n_fixed']:>8}{d['n_broken']:>8}{d['net']:>+6}{d['net_pp']:>+9.2f}{d['stage_acc']:>11.2f}")


if __name__ == "__main__":
    main()
