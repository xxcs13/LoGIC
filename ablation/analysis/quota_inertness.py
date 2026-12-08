"""0-GPU falsifier: does a margin-proportional nomination quota change the fed set at all?

Deployed, every surviving concept nominates the same `k` frames. The proposed change keeps the TOTAL
number of nomination slots identical and splits it across concepts in proportion to how far each clears
its own chance null, with a floor of one slot so that a concept the gate admitted cannot be silenced by
the allocation. Everything downstream -- the per-frame test where deployed, the union, the global
max-over-survivors re-rank, the cap -- is untouched, so the quota is the only variable.

If the resulting fed set is nearly the one the uniform quota produces, the redesign cannot matter and is
killed here rather than after three GPU-hours. Three directions were killed this way today.

Each row's answer candidates stand in for the deployed sub-queries; the router's keywords are a VLM
forward and are not recoverable offline. The quantity measured is a structural property of the
allocation rule, so the proxy is informative.

PRE-REGISTERED (written before the numbers were seen):
    median Jaccard between the two fed sets >= 0.95  -> INERT, kill the direction.
    median Jaccard <= 0.85                           -> the allocation genuinely re-composes the fed
                                                        set; proceed to a deployment.
    in between                                       -> weak; decide with the author, do not build on
                                                        this measurement alone.
Also reported: fed-frame count under each rule. The slot budget is held EXACTLY by a largest-remainder
allocation, but the union and the per-frame test can still shift the final count; a shift beyond 5%
would confound any later accuracy result with the count, which is the dominant variable here.

Usage: python ablation/analysis/quota_inertness.py [n_rows_per_benchmark]
"""
from __future__ import annotations

import json
import os
import sys

os.environ.setdefault("PE_TEXT_ONLY", "1")
import torch

torch.set_num_threads(2)
sys.path.insert(0, "/share/logic")
os.chdir("/share/logic")

from utils.pe_rag.encoder import embed_text
from utils.pe_rag.retrieve import _select_topk, chance_sharpness

CACHE = "graphs/pe_index/PE-Core-L14-336"
K, CAP = 16, 96

RUNS = [
    ("VideoMME", "eval/exp/verify_vmme_q25_2026-07-24/qwenvl25_7b/videomme/output.json", True),
    ("MLVU", "eval/exp/verify_mlvu_q25_2026-07-24/qwenvl25_7b/mlvu/output.json", False),
]


def select_with_quota(sims, frame_idx, survivors, slots, tau, frame_null, cap=CAP):
    """The deployed pipeline with a per-concept nomination quota supplied explicitly."""
    chosen = set()
    for j, q in zip(survivors, slots):
        col = sims[:, j]
        top = torch.topk(col, min(int(q), len(col)))
        if frame_null:
            mu = float(col.mean())
            det = [int(i) for v, i in zip(top.values.tolist(), top.indices.tolist()) if v - mu > tau]
            chosen.update(det)
        else:
            chosen.update(top.indices.tolist())
    if not chosen:
        return []
    rows = sorted(chosen)
    glob = sims[rows][:, survivors].max(dim=1).values
    order = torch.topk(glob, min(cap, len(rows))).indices.tolist()
    return sorted(int(frame_idx[rows[i]]) for i in order)


def main(per_bench=60):
    for label, path, frame_null in RUNS:
        d = json.load(open(path))
        rows = d.get("output", d) if isinstance(d, dict) else d
        rows = [r for r in rows if r.get("pe_diag")]
        jac, fed_u, fed_p, n = [], 0, 0, 0
        for r in rows:
            if n >= per_bench:
                break
            p = os.path.join(CACHE, f"{os.path.splitext(r['video_name'])[0]}.pt")
            if not os.path.exists(p):
                continue
            emb = torch.load(p, map_location="cpu")["emb"].float()
            if emb.shape[0] < K:
                continue
            cands = [c.strip() for c in r["candidates"]]
            if len(cands) < 4:
                continue
            temb = embed_text(cands, device="cpu")
            sims = emb @ temb.T
            fidx = torch.arange(emb.shape[0]) * 2
            tau = chance_sharpness(emb, K)
            base, diag = _select_topk(sims, fidx, K, CAP, True, tau, frame_null=frame_null)
            surv = diag["kept"]
            if len(surv) < 2 or not base:
                continue
            # margin over the null, clamped positive: a survivor always holds some share
            marg = []
            for j in surv:
                col = sims[:, j]
                top = torch.topk(col, min(K, len(col))).values
                marg.append(max(float(top.mean() - col.mean()) - tau, 1e-6))
            total = K * len(surv)
            s = sum(marg)
            # largest-remainder allocation: every survivor keeps at least one slot and the slots sum
            # to EXACTLY the uniform budget, so the comparison cannot be contaminated by fed count.
            raw = [total * m / s for m in marg]
            slots = [max(1, int(x)) for x in raw]
            rem = sorted(range(len(raw)), key=lambda i: -(raw[i] - int(raw[i])))
            while sum(slots) < total:
                for i in rem:
                    slots[i] += 1
                    if sum(slots) >= total:
                        break
            order_big = sorted(range(len(slots)), key=lambda i: -slots[i])
            while sum(slots) > total:
                moved = False
                for i in order_big:
                    if slots[i] > 1:
                        slots[i] -= 1; moved = True
                        if sum(slots) <= total:
                            break
                if not moved:
                    break
            assert sum(slots) == total or min(slots) == 1
            var = select_with_quota(sims, fidx, surv, slots, tau, frame_null)
            if not var:
                continue
            a, b = set(base), set(var)
            jac.append(len(a & b) / len(a | b))
            fed_u += len(a); fed_p += len(b); n += 1
        if not n:
            print(f"\n=== {label} === no usable rows")
            continue
        med = sorted(jac)[len(jac) // 2]
        print(f"\n=== {label} — {n} gated rows ===")
        print(f"  median Jaccard between fed sets : {med:.3f}")
        print(f"  fed frames  uniform quota {fed_u/n:5.1f}   margin quota {fed_p/n:5.1f}"
              f"   ({100*(fed_p-fed_u)/max(1,fed_u):+.1f}%)")
        verdict = ("INERT - kill" if med >= 0.95 else
                   "PROCEED" if med <= 0.85 else "WEAK - author decision")
        print(f"  pre-registered verdict: {verdict}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 60)
