"""Cross-modal frame selection over a precomputed PE frame index (encoder-agnostic)."""
from __future__ import annotations

import torch


def chance_sharpness(frame_emb, k: int, n_dirs: int = 64, seed: int = 0):
    """Mean top-k-sim-minus-mean-sim of `n_dirs` random unit text directions against this video's
    frames (per-video chance-level peak-sharpness); fixed seed for per-video determinism."""
    g = torch.Generator().manual_seed(seed)
    u = torch.randn(frame_emb.shape[1], n_dirs, generator=g).to(frame_emb.device)
    u = u / u.norm(dim=0, keepdim=True)
    c = frame_emb.float() @ u                                  # [N frames, n_dirs]
    k = min(max(1, int(k)), c.shape[0])
    return float((torch.topk(c, k, dim=0).values.mean(0) - c.mean(0)).mean())




def _hold_budget(sims, frame_idx, budget: int, sel, diag):
    """Re-rank a candidate selection to exactly `budget` frames, topping up from the global ranking
    (max cosine over surviving qterms) when the candidate set is smaller than `budget`."""
    if budget <= 0 or not diag["kept"]:
        return sel, dict(diag, n_frames=len(sel), budget=budget)
    inv = {int(frame_idx[r]): r for r in range(len(frame_idx))}
    pool = {inv[s] for s in sel if s in inv}
    glob = sims[:, diag["kept"]].max(dim=1).values
    if len(pool) < budget:                                     # candidate set smaller than the deployed one
        for r in torch.argsort(glob, descending=True).tolist():
            pool.add(r)
            if len(pool) >= budget:
                break
    rows = sorted(pool)
    take = min(budget, len(rows))
    order = torch.topk(glob[rows], take).indices.tolist()
    out = sorted(int(frame_idx[rows[i]]) for i in order)
    return out, dict(diag, n_frames=len(out), budget=budget)


def center_cols(sims):
    """Per-column mean-subtraction (sim - column mean); monotone within a column, so it only affects
    cross-column ranking."""
    return sims - sims.mean(dim=0, keepdim=True)


def select_gate_ablated(sims, frame_idx, k_per_term: int, global_cap: int, sharpness_tau: float,
                        frame_null: bool, level: str, col_center: bool = False):
    """Selection with the chance reference weakened, held to the frame count the deployed rule
    produces. level='none': no chance reference anywhere (raw top-k). level='term': concept-level
    reference only. col_center: rank the ablated candidate set on mean-centered similarities
    (retrieve.center_cols) instead of raw cosines. Measurement-only.
    Returns (raw_video frame indices ascending, diag dict)."""
    dep, _ = _select_topk(sims, frame_idx, k_per_term, global_cap, True, sharpness_tau,
                          frame_null=frame_null)
    weak = (level != "none")
    sims_r = center_cols(sims) if col_center else sims
    sel, diag = _select_topk(sims_r, frame_idx, k_per_term, global_cap, weak, sharpness_tau,
                             frame_null=False)
    out, d = _hold_budget(sims_r, frame_idx, len(dep), sel, diag)
    return out, dict(d, gate_ablate=level, col_center=col_center)





def _select_topk(sims, frame_idx, k_per_term: int, global_cap: int,
                 weak_filter: bool, sharpness_tau: float, frame_null: bool = False,
                 compose_null: bool = False):
    """Pure-tensor core of precise selection (no model; offline-testable). sims [N,M] = frame·qterm cosine.
    Per qterm: its top-k_per_term frames; if weak_filter, drop a qterm whose peak-sharpness
    (mean of its top-k sims - mean of all its sims) < sharpness_tau. Union survivors, re-rank globally
    by max cosine over surviving qterms, cap to global_cap.
    frame_null (--pe_frame_null): per-frame chance detection in place of the fixed top-k quota --
    within a qterm's top-k keep only frames whose prominence (sim - column mean) exceeds
    sharpness_tau; a qterm with zero detected frames is dropped.
    compose_null (--pe_null_compose): run both granularities instead of letting the frame-level
    test replace the concept-level one. Measurement-only (both default False).
    Returns (raw_video frame indices ascending, diag dict)."""
    n, m = sims.shape
    k = max(1, int(k_per_term))
    kept, dropped, chosen = [], [], set()
    for j in range(m):
        col = sims[:, j]
        top = torch.topk(col, min(k, n))
        if frame_null:
            if compose_null and weak_filter and \
                    float(top.values.mean() - col.mean()) < sharpness_tau:
                dropped.append(j); continue
            mu = float(col.mean())
            det = [int(i) for v, i in zip(top.values.tolist(), top.indices.tolist())
                   if v - mu > sharpness_tau]
            if not det:
                dropped.append(j)
            else:
                kept.append(j); chosen.update(det)
            continue
        if weak_filter and float(top.values.mean() - col.mean()) < sharpness_tau:
            dropped.append(j); continue
        kept.append(j); chosen.update(top.indices.tolist())
    fell_back = False
    if not chosen:                                             # no concept cleared the null
        fell_back = True
        j = int(sims.max(dim=0).values.argmax())
        kept, dropped = [j], [c for c in range(m) if c != j]
        chosen.update(torch.topk(sims[:, j], min(k, n)).indices.tolist())
    rows = sorted(chosen)
    sub = sims[rows][:, kept].max(dim=1).values                # per-row max over SURVIVING qterms
    order = torch.topk(sub, min(int(global_cap), len(rows))).indices.tolist()
    sel_rows = sorted(rows[i] for i in order)
    sel = [int(frame_idx[r]) for r in sel_rows]
    return sel, {"kept": kept, "dropped": dropped, "n_frames": len(sel), "fell_back": fell_back}
