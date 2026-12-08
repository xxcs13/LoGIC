"""Per-video PE frame-embedding index (the offline 'parse'): lazy disk cache of frame embeddings.

The payload's stride is checked against the requested stride on load; a mismatch re-embeds and
overwrites the file, and legacy payloads without a stride field are treated as stride 2.
"""
from __future__ import annotations

import os
import torch

from .encoder import embed_frames

_LEGACY_STRIDE = 2          # payloads written before the "stride" field existed
_MEM_CACHE_SIZE = 2
_MEM = {}                   # (model_id, video_stem) -> {"emb", "idx", "stride"}; insertion-ordered LRU


def _mem_put(key, payload):
    _MEM.pop(key, None)
    _MEM[key] = payload
    while len(_MEM) > _MEM_CACHE_SIZE:
        _MEM.pop(next(iter(_MEM)))


def video_frame_embeddings(video_name, raw_video, stride: int = 2,
                           model_id: str = "PE-Core-L14-336", cache_dir: str = "graphs/pe_index"):
    """Embed frames at `stride` (1 per `stride`s @1fps), cache to disk, return
    (emb [N,D], frame_idx [N] into raw_video)."""
    stem = str(video_name).rsplit('.', 1)[0]
    key = (model_id, stem)
    hit = _MEM.get(key)
    if hit is not None and hit["stride"] == int(stride):
        _mem_put(key, hit)                                  # refresh recency
        return hit["emb"], hit["idx"]
    path = os.path.join(cache_dir, model_id, f"{stem}.pt")
    if os.path.exists(path):
        d = torch.load(path)
        cached_stride = int(d.get("stride", _LEGACY_STRIDE))
        if cached_stride == int(stride):
            _mem_put(key, {"emb": d["emb"], "idx": d["idx"], "stride": cached_stride})
            return d["emb"], d["idx"]
        # stride mismatch -> re-embed below and overwrite the file
    idx = list(range(0, len(raw_video), max(1, stride)))
    emb = embed_frames(raw_video[idx], model_id=model_id)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    idx = torch.tensor(idx)
    torch.save({"emb": emb, "idx": idx, "stride": int(stride)}, path)
    _mem_put(key, {"emb": emb, "idx": idx, "stride": int(stride)})
    return emb, idx
