"""Frame-collection view of the PE frame index — the retrieval substrate.

`FrameSet.select(qterms)` is the single retrieval entry point.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .encoder import embed_text
from .index import video_frame_embeddings
from .retrieve import _select_topk, chance_sharpness, select_gate_ablated


@dataclass
class FrameSet:
    """`emb` [N,D] L2-normalized PE frame features, `frame_idx` [N] raw_video indices, `fps` to derive
    frame timestamps."""
    emb: torch.Tensor
    frame_idx: torch.Tensor
    fps: float = 1.0

    @classmethod
    def from_video(cls, video_name, raw_frames, *, stride: int = 2,
                   model_id: str = "PE-Core-L14-336", fps: float = 1.0):
        """Build from the cached PE frame index (reuses the disk cache; no re-embedding)."""
        emb, frame_idx = video_frame_embeddings(video_name, raw_frames, stride=stride, model_id=model_id)
        return cls(emb=emb, frame_idx=frame_idx, fps=fps)

    def select(self, qterms, *, k_per_term: int = 16, global_cap: int = 96, weak_filter: bool = True,
               sharpness_tau: float = 0.05, model_id: str = "PE-Core-L14-336",
               frame_null: bool = False, gate_ablate: str = None, compose_null: bool = False,
               null_seed: int = 0, null_ndirs: int = 64, col_center: bool = False):
        """Embed qterms, score frames, return (selected raw_video frame indices ascending, diag dict)."""
        empty = {"kept": [], "dropped": [], "n_frames": 0}
        if len(self.emb) == 0 or not qterms:
            return [], empty
        temb = embed_text(qterms, model_id=model_id)
        if len(temb) == 0:
            return [], empty
        sims = self.emb @ temb.T                                   # [N frames, M subqueries] cosine
        return self.select_from_sims(sims, k_per_term=k_per_term, global_cap=global_cap,
                                     weak_filter=weak_filter, sharpness_tau=sharpness_tau,
                                     frame_null=frame_null, gate_ablate=gate_ablate,
                                     compose_null=compose_null, null_seed=null_seed, null_ndirs=null_ndirs,
                                     col_center=col_center)

    def select_from_sims(self, sims, *, k_per_term: int = 16, global_cap: int = 96,
                         weak_filter: bool = True, sharpness_tau: float = 0.05,
                         frame_null: bool = False, gate_ablate: str = None, compose_null: bool = False,
                         null_seed: int = 0, null_ndirs: int = 64, col_center: bool = False):
        """Model-free selection core. sims [N,M] = frame-subquery cosine; sharpness_tau=None resolves to the
        per-video chance-level threshold. gate_ablate, compose_null, null_seed, null_ndirs, col_center are
        measurement-only; the defaults give the deployed selection."""
        if sharpness_tau is None:
            sharpness_tau = chance_sharpness(self.emb, k_per_term, seed=null_seed, n_dirs=null_ndirs)
        if gate_ablate:
            return select_gate_ablated(sims, self.frame_idx, k_per_term, global_cap, sharpness_tau,
                                       frame_null, gate_ablate, col_center=col_center)
        return _select_topk(sims, self.frame_idx, k_per_term, global_cap, weak_filter,
                            sharpness_tau, frame_null=frame_null, compose_null=compose_null)
