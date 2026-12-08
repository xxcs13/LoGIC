"""Contiguous scene segmentation via Perception-Encoder change-points."""
import numpy as np
import torch
from utils.pe_rag.index import video_frame_embeddings


def scene_bounds_from_emb(emb, idx, max_boundaries):
    """Adjacent-frame cosine change-points -> contiguous (lo, hi) raw-frame ranges (half-open).

    Select at most `max_boundaries` boundary positions from the largest cosine drops. The thresholded
    drops determine the candidate set; one lowest-similarity fallback is retained when that set is empty.
    """
    E = emb / (emb.norm(dim=-1, keepdim=True) + 1e-6)
    adj = (E[:-1] * E[1:]).sum(-1)                       # adjacent-frame cosine
    n = len(idx)
    il = idx.tolist() if hasattr(idx, "tolist") else list(idx)
    if n <= 2:
        return [(int(il[0]), int(il[-1]) + 1)]
    k = min(max_boundaries, max(1, int((adj < adj.median() - adj.std()).sum())))
    cut = set(int(i) for i in torch.topk(-adj, k).indices.tolist())
    bounds, start = [], 0
    for i in range(n - 1):
        if i in cut:
            # close at the NEXT cut's raw index so scenes tile the raw range exactly:
            # scene k = [il[start_k], il[start_{k+1}})
            bounds.append((int(il[start]), int(il[i + 1]))); start = i + 1
    bounds.append((int(il[start]), int(il[-1]) + 1))
    return [b for b in bounds if b[1] > b[0]]


def _scene_relevance_runs(emb, idx, event_emb, max_boundaries):
    """# of CONTIGUOUS above-chance-null relevance runs to the event, over scenes segmented with at most
    `max_boundaries` PE boundary positions."""
    E = emb / (emb.norm(dim=-1, keepdim=True) + 1e-6)
    idx_list = idx.tolist() if hasattr(idx, "tolist") else list(idx)
    pos = {int(v): i for i, v in enumerate(idx_list)}
    sc = []
    for lo, hi in scene_bounds_from_emb(emb, idx, max_boundaries):
        rows = [pos[v] for v in range(lo, hi) if v in pos] or [0]
        m = E[rows].mean(0)
        sc.append(m / (m.norm() + 1e-8))
    S = torch.stack(sc)
    rel = (S @ event_emb).float().numpy()
    # scene-level isotropic chance-null: same primitive as frame retrieval (utils/pe_rag/retrieve.py
    # chance_sharpness), k=1 (max) form on the scene-mean cloud.
    from utils.pe_rag.retrieve import chance_sharpness
    tau = chance_sharpness(S, k=1)
    det = (rel - rel.mean()) > tau
    return int(np.sum(det[1:] & ~det[:-1]) + (1 if len(det) and det[0] else 0))


def scene_run_count(video_name, raw_frames, event_emb, stride=2, model_id="PE-Core-L14-336"):
    """Model-agnostic recurrence COUNT (0-VLM, parameter-free): sweep the scene granularity from one
    boundary up to the video's own threshold-qualified change-point count, and return the MODE run-count
    across the sweep. Uses NO option/answer information. event_emb: L2-normalized PE text embedding of
    the event phrase."""
    from collections import Counter
    emb, idx = video_frame_embeddings(video_name, raw_frames, stride=stride, model_id=model_id)
    emb = emb.float()
    E = emb / (emb.norm(dim=-1, keepdim=True) + 1e-6)
    adj = (E[:-1] * E[1:]).sum(-1)                                   # adjacent-frame cosine
    natural = int((adj < adj.median() - adj.std()).sum())           # threshold-qualified boundaries
    hmax = max(1, natural)
    counts = [_scene_relevance_runs(emb, idx, event_emb, h) for h in range(1, hmax + 1)]
    return Counter(counts).most_common(1)[0][0]
