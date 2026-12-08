"""Null calibration of the per-video chance-null tau (0-GPU, CPU text encoder).

Question: is the isotropic-direction tau a sensible floor for REAL text queries,
which are anisotropic in CLIP-style spaces?  We measure, per video:
  - tau = chance_sharpness(emb, k=16)  (the deployed isotropic null)
  - the empirical peak-sharpness distribution of (a) real query terms drawn from
    OTHER videos' rows (realistic text, null w.r.t. this video, may contain
    accidental true matches -> an UPPER bound on FPR) and (b) word-shuffled
    variants of those terms (text-cone-realistic but semantically broken)
  - realized FPR of the S > tau gate under both null pools
  - the quantile at which tau sits inside each null distribution
  - retention rate of the video's OWN terms (context)
"""
import json, os, random, sys

os.environ.setdefault("PE_TEXT_ONLY", "1")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, "/share/mosaic")
os.chdir("/share/mosaic")

import torch
from utils.pe_rag.retrieve import chance_sharpness
from utils.pe_rag.encoder import embed_text

DUMP = "/share/mosaic/eval/exp/videomme_own_baseline_qwen25vl_2026-07-18/qwenvl25_7b/videomme/output.json"
CACHE = "/share/mosaic/graphs/pe_index/PE-Core-L14-336"
OUT = "/share/mosaic/eval/exp/gate_calibration_2026-07-22/null_calibration.json"
N_VIDEOS = 60
POOL_SIZE = 400
K = 16
rng = random.Random(0)


def strip_letter(c):
    import re
    return re.sub(r"^[A-E][\.\)]\s*", "", c.strip())


def row_terms(r):
    info = r.get("info") or {}
    kw = info.get("keywords") or []
    kw = [str(k) for k in kw] if isinstance(kw, list) else []
    return [t for t in kw + [strip_letter(c) for c in (r.get("candidates") or [])] if t]


def shuffle_words(t):
    w = t.split()
    rng.shuffle(w)
    return " ".join(w)


def sharpness(sims_col, k):
    top = torch.topk(sims_col, min(k, sims_col.shape[0]), dim=0).values
    return float(top.mean() - sims_col.mean())


def main():
    rows = json.load(open(DUMP))
    vid_terms = {}
    for r in rows:
        if r.get("pe_diag") is None:
            continue
        vid_terms.setdefault(r["video_name"], set()).update(row_terms(r))
    vids = [v for v in vid_terms
            if os.path.exists(os.path.join(CACHE, v.rsplit(".", 1)[0] + ".pt"))]
    rng.shuffle(vids)
    vids = vids[:N_VIDEOS]

    all_terms = sorted({t for v, ts in vid_terms.items() for t in ts})
    rng.shuffle(all_terms)
    pool = all_terms[:POOL_SIZE]
    pool_shuf = [shuffle_words(t) for t in pool]
    print(f"{len(vids)} videos, pool {len(pool)} terms; embedding on CPU...", flush=True)
    emb_pool = embed_text(pool, device="cpu")
    emb_shuf = embed_text(pool_shuf, device="cpu")

    per_video = []
    for i, v in enumerate(vids):
        d = torch.load(os.path.join(CACHE, v.rsplit(".", 1)[0] + ".pt"))
        emb = d["emb"].float()
        tau = chance_sharpness(emb, K)
        own = sorted(vid_terms[v])
        own_lc = {t.lower() for t in own}
        null_idx = [j for j, t in enumerate(pool) if t.lower() not in own_lc]
        sims = emb @ emb_pool.T          # [N, P]
        sims_sh = emb @ emb_shuf.T
        S_null = [sharpness(sims[:, j], K) for j in null_idx]
        S_shuf = [sharpness(sims_sh[:, j], K) for j in null_idx]
        emb_own = embed_text(own, device="cpu")
        sims_own = emb @ emb_own.T
        S_own = [sharpness(sims_own[:, j], K) for j in range(len(own))]
        fpr = sum(1 for s in S_null if s > tau) / len(S_null)
        fpr_sh = sum(1 for s in S_shuf if s > tau) / len(S_shuf)
        q = sum(1 for s in S_null if s <= tau) / len(S_null)
        q_sh = sum(1 for s in S_shuf if s <= tau) / len(S_shuf)
        keep_own = sum(1 for s in S_own if s > tau) / max(1, len(S_own))
        per_video.append({"video": v, "tau": tau, "n_null": len(S_null),
                          "fpr_real": fpr, "fpr_shuffled": fpr_sh,
                          "tau_quantile_real": q, "tau_quantile_shuffled": q_sh,
                          "own_term_retention": keep_own})
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{len(vids)} done", flush=True)

    def agg(key):
        xs = sorted(x[key] for x in per_video)
        n = len(xs)
        return {"mean": sum(xs) / n, "median": xs[n // 2], "p10": xs[n // 10], "p90": xs[(9 * n) // 10]}

    summary = {k: agg(k) for k in
               ("fpr_real", "fpr_shuffled", "tau_quantile_real", "tau_quantile_shuffled", "own_term_retention", "tau")}
    json.dump({"summary": summary, "per_video": per_video}, open(OUT, "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
