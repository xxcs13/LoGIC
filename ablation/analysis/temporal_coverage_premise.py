"""Premise check for temporal-coverage admission: is the admitted evidence temporally redundant?

The deployed rule admits, per concept, the frames of its top-k that clear the video's chance floor.
Because adjacent frame embeddings are strongly correlated, those frames may all come from one moment,
which would spend the context budget on near-duplicates while other moments that also clear the floor
are never considered (the quota cuts them off). A coverage-aware admission rule is only worth building
if that is actually what happens.

Measured per admitted concept, on the deployed geometry:
  span      - temporal extent of the admitted frames as a fraction of the video's indexed duration
  runs      - number of temporally contiguous groups the admitted frames form
  redundancy- mean pairwise cosine among the admitted frames' embeddings
  headroom  - frames in the WHOLE video clearing the floor, divided by the number admitted; the
              quota only binds, and coverage can only be reallocated, when this exceeds 1

Answer candidates stand in for the deployed sub-queries; the router's keywords are a VLM output and
are not recoverable offline.

PRE-REGISTERED (written before the numbers were seen):
  PREMISE HOLDS  if median span < 0.10 AND median redundancy > 0.85 AND median headroom >= 1.5
                 -> the admitted set is a redundant cluster and there is other null-clearing evidence
                    to reallocate to; build the coverage rule.
  PREMISE FAILS  if median span > 0.30 OR median headroom < 1.2
                 -> the admitted evidence is already temporally spread, or there is nothing to
                    reallocate; the direction dies here with no GPU spent.
  Anything else is MIXED and is reported as such for an explicit decision.

Usage: python ablation/analysis/temporal_coverage_premise.py [rows_per_benchmark]
"""
from __future__ import annotations

import json
import os
import sys

os.environ.setdefault("PE_TEXT_ONLY", "1")
import torch

torch.set_num_threads(4)
sys.path.insert(0, "/share/logic")
os.chdir("/share/logic")

from utils.pe_rag.encoder import embed_text
from utils.pe_rag.retrieve import chance_sharpness

CACHE = "graphs/pe_index/PE-Core-L14-336"
K = 16

CELLS = [
    ("VideoMME", "eval/exp/final_videomme_q25_2026-07-30/qwenvl25_7b/videomme/output.json"),
    ("MLVU", "eval/exp/final_mlvu_q25_2026-07-30/qwenvl25_7b/mlvu/output.json"),
    ("LVB", "eval/exp/final_lvb_q25_2026-07-30/qwenvl25_7b/lvb/output.json"),
]


def med(v):
    return sorted(v)[len(v) // 2] if v else float("nan")


def main(per=40):
    print(f"{'bench':<10}{'concepts':>9}{'span':>9}{'runs':>7}{'redund':>9}{'headroom':>10}  verdict")
    for tag, dump in CELLS:
        d = json.load(open(dump))
        rows = d.get("output", d) if isinstance(d, dict) else d
        gated = [r for r in rows if r.get("pe_diag")]
        spans, runs, red, head = [], [], [], []
        n = 0
        for r in gated:
            if n >= per:
                break
            p = os.path.join(CACHE, os.path.splitext(r["video_name"])[0] + ".pt")
            if not os.path.exists(p):
                continue
            emb = torch.load(p, map_location="cpu")["emb"].float()
            F = emb.shape[0]
            if F < K:
                continue
            cands = [c.strip() for c in r["candidates"]]
            sims = emb @ embed_text(cands, device="cpu").T
            tau = chance_sharpness(emb, K)
            n += 1
            for j in range(sims.shape[1]):
                col = sims[:, j]
                mu = float(col.mean())
                top = torch.topk(col, min(K, F))
                adm = [int(i) for v, i in zip(top.values.tolist(), top.indices.tolist()) if v - mu > tau]
                if len(adm) < 2:
                    continue
                adm.sort()
                spans.append((adm[-1] - adm[0]) / max(1, F - 1))
                runs.append(1 + sum(1 for a, b in zip(adm[:-1], adm[1:]) if b - a > 1))
                E = emb[adm]
                pw = E @ E.T
                m = len(adm)
                red.append(float((pw.sum() - m) / (m * (m - 1))))
                clearing = int(((col - mu) > tau).sum())
                head.append(clearing / len(adm))
        ms, mr, mred, mh = med(spans), med(runs), med(red), med(head)
        if ms < 0.10 and mred > 0.85 and mh >= 1.5:
            v = "PREMISE HOLDS"
        elif ms > 0.30 or mh < 1.2:
            v = "PREMISE FAILS"
        else:
            v = "MIXED"
        print(f"{tag:<10}{len(spans):>9}{ms:>9.3f}{mr:>7.1f}{mred:>9.3f}{mh:>10.2f}  {v}")
    print("\nspan/runs/redundancy/headroom are medians over admitted concepts.")
    print("headroom = null-clearing frames in the whole video / frames actually admitted.")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 40)
