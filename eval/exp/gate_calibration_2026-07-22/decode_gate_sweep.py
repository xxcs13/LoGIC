"""Offline decode-gate sensitivity sweep over deployed dumps (0-GPU).

Re-scores the self-normalized prior-contrastive decode decision on the REAL
deployment letter logits (z_full / z_prior stashed per row) while varying the
gate value applied to the two arms:
  agreement arm    : override iff (e[cand] - e[base]) / sigma > g_agree
  disagreement arm : flip iff (zf[t1]-zf[t2]) / sigma < g_dis and e[t2]>e[t1]>?; e[t2]>0
Deployed value is 1.0 for both.  Flat accuracy across the sweep supports the
"not tuned" claim; a peak at 1.0 would refute it.

Outputs decode-stage accuracy (decision applied to pred_base) per gate value,
plus a reproduction check of the deployed g=1.0 decision against pred_holistic
(pre-operator answer) where stashed.
"""
import json, math, statistics, sys

DUMPS = {
    "videomme_qwen25vl": "/share/mosaic/eval/exp/videomme_own_baseline_qwen25vl_2026-07-18/qwenvl25_7b/videomme/output.json",
    "mlvu_qwen25vl":     "/share/mosaic/eval/exp/mlvu_own_baseline_2026-07-17/qwenvl25_7b/mlvu/output.json",
    "videomme_qwen2vl":  "/share/mosaic/eval/exp/videomme_own_baseline_qwen2vl_2026-07-18/qwenvl2_7b/videomme/output.json",
}
GATES = [0.5, 0.75, 1.0, 1.25, 1.5]


def softmax(z):
    m = max(z); e = [math.exp(x - m) for x in z]; s = sum(e)
    return [x / s for x in e]


def decide(zf, zp, g_agree, g_dis):
    """Return corrected option index or None (keep base). Mirrors utils/decode/selfnorm.py
    with the two gate values parameterized (deployed: 1.0 / 1.0)."""
    C = len(zf)
    base = max(range(C), key=lambda i: zf[i])
    mu = sum(zf) / C
    sigma = max(math.sqrt(sum((x - mu) ** 2 for x in zf) / C), 1e-9)
    e = [f - p for f, p in zip(zf, zp)]
    pbase = max(range(C), key=lambda i: zp[i])
    if base == pbase:
        f = softmax(zf)
        fbar = sum(f) / C
        cands = [i for i in range(C) if f[i] >= fbar]
        cand = max(cands, key=lambda i: e[i])
        if cand != base and (e[cand] - e[base]) / sigma > g_agree:
            return cand
        return None
    order = sorted(range(C), key=lambda i: -zf[i])
    t1, t2 = order[0], order[1]
    if (zf[t1] - zf[t2]) / sigma < g_dis and e[t2] > e[t1] and e[t2] > 0:
        return t2
    return None


def load_rows(path):
    rows, seen = [], set()
    for r in json.load(open(path)):
        k = (r.get("video_name"), r.get("question"))
        if k in seen:
            continue
        seen.add(k)
        if r.get("z_full") and r.get("z_prior") and r.get("letters") and r.get("pred_base"):
            rows.append(r)
    return rows


def acc(preds, answers):
    return sum(1 for p, a in zip(preds, answers) if p == a) / len(preds)


def main():
    out = {}
    for name, path in DUMPS.items():
        rows = load_rows(path)
        answers = [r["answer"].strip() for r in rows]
        base_acc = acc([r["pred_base"].strip() for r in rows], answers)
        res = {"n_rows": len(rows), "decode_off_acc": base_acc, "joint": {}, "agree_only": {}, "dis_only": {}}
        # reproduction check at deployed gates
        repro_mismatch = 0
        for r in rows:
            d = decide(r["z_full"], r["z_prior"], 1.0, 1.0)
            pred = r["letters"][d] if d is not None else r["pred_base"].strip()
            ph = (r.get("pred_holistic") or pred).strip()
            if pred != ph:
                repro_mismatch += 1
        res["repro_mismatch_vs_pred_holistic"] = repro_mismatch
        for g in GATES:
            for key, (ga, gd) in {"joint": (g, g), "agree_only": (g, 1.0), "dis_only": (1.0, g)}.items():
                preds = []
                fired = 0
                for r in rows:
                    d = decide(r["z_full"], r["z_prior"], ga, gd)
                    if d is not None:
                        fired += 1
                        preds.append(r["letters"][d].strip())
                    else:
                        preds.append(r["pred_base"].strip())
                res[key][str(g)] = {"acc": round(acc(preds, answers) * 100, 3), "fired": fired}
        out[name] = res
        print(name, json.dumps(res, indent=1)[:400])
    json.dump(out, open("/share/mosaic/eval/exp/gate_calibration_2026-07-22/decode_gate_sweep.json", "w"), indent=1)
    print("written decode_gate_sweep.json")


if __name__ == "__main__":
    main()
