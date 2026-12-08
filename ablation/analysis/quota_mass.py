"""0-GPU: is there any mass to reallocate if the per-concept quota followed evidence strength?

Every concept nominates the same `k` frames regardless of how far it clears its own chance null. A
natural redesign is to let the quota follow the margin, holding the total fixed. Whether that can do
anything depends on a structural fact this script measures: after the union and the global
max-over-surviving-concepts re-rank, do the weakly-clearing concepts actually contribute frames to the
fed set, or does the re-rank already discard them?

The same question already answered `--pe_gate_ablate`: dropping a weak concept barely changes the top-N
because its frames were going to lose the re-rank anyway. If the re-rank also strips a weak concept's
nominations, then giving it fewer slots changes nothing and the redesign is inert before it is built.

Each row's answer candidates stand in for the deployed sub-queries (the router's keywords are a VLM
forward and are not recoverable offline). Concept-strength geometry is a property of the selection
rule rather than of which particular terms are used, so the proxy is informative for this question.

PRE-REGISTERED (written before the numbers were seen), on the fed set:
  Let concepts be ranked by their margin over the null. "Weak half" = the lower half of surviving
  concepts by that margin.
    weak half contributes <= 20% of fed frames, or the single strongest concept wins >= 50%
        -> the re-rank already concentrates the budget on strong concepts. Quota reallocation has
           almost nothing to move. DEPRIORITIZE.
    weak half contributes >= 35% of fed frames
        -> weak concepts hold real budget mass that a margin-proportional quota would redirect. BUILD.
    otherwise -> inconclusive; decide on a further measurement, not on this one.

Usage: python ablation/analysis/quota_mass.py [n_rows_per_benchmark]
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


def main(per_bench=60):
    for label, path, frame_null in RUNS:
        d = json.load(open(path))
        rows = d.get("output", d) if isinstance(d, dict) else d
        rows = [r for r in rows if r.get("pe_diag")]
        n = 0
        strongest_share = weak_share = 0.0
        nom_kept_strong = nom_kept_weak = 0.0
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
            sel, diag = _select_topk(sims, fidx, K, CAP, True, tau, frame_null=frame_null)
            kept = diag["kept"]
            if len(kept) < 2 or not sel:
                continue
            # margin over the null for each surviving concept
            margin = {}
            for j in kept:
                col = sims[:, j]
                top = torch.topk(col, min(K, len(col))).values
                margin[j] = float(top.mean() - col.mean()) - tau
            order = sorted(kept, key=lambda j: -margin[j])
            half = max(1, len(order) // 2)
            strong, weak = set(order[:half]), set(order[half:])
            # attribute each fed frame to the surviving concept that wins it under the re-rank
            inv = {int(fidx[i]): i for i in range(len(fidx))}
            rowsel = [inv[s] for s in sel if s in inv]
            if not rowsel:
                continue
            winner = sims[rowsel][:, kept].argmax(dim=1).tolist()
            win_j = [kept[w] for w in winner]
            strongest = order[0]
            strongest_share += sum(1 for j in win_j if j == strongest) / len(win_j)
            weak_share += sum(1 for j in win_j if j in weak) / len(win_j)
            # how much of each group's nomination quota survives into the fed set
            for grp, acc in ((strong, "s"), (weak, "w")):
                got = sum(1 for j in win_j if j in grp)
                quota = len(grp) * min(K, len(emb))
                if acc == "s":
                    nom_kept_strong += got / quota
                else:
                    nom_kept_weak += got / quota
            n += 1
        if not n:
            print(f"\n=== {label} === no usable rows")
            continue
        ws = 100 * weak_share / n
        ss = 100 * strongest_share / n
        print(f"\n=== {label} — {n} gated rows ===")
        print(f"  share of fed frames won by the STRONGEST concept : {ss:5.1f}%")
        print(f"  share of fed frames won by the WEAK HALF          : {ws:5.1f}%")
        print(f"  fraction of nominations surviving the re-rank     : "
              f"strong half {100*nom_kept_strong/n:4.1f}%   weak half {100*nom_kept_weak/n:4.1f}%")
        verdict = ("DEPRIORITIZE" if (ws <= 20 or ss >= 50) else "BUILD" if ws >= 35 else "INCONCLUSIVE")
        print(f"  pre-registered verdict: {verdict}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 60)
