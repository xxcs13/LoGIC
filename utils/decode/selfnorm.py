"""Self-normalized prior-contrastive decoder (flag-gated via ``--enable_decode``)."""
from __future__ import annotations

import torch


def selfnorm_decide(zf: torch.Tensor, zp: torch.Tensor, agree_only: bool = False) -> int | None:
    """``zf``/``zp``: option-letter logits with / without video+subtitles. Returns the corrected option
    index, or ``None`` to keep the baseline argmax. ``agree_only`` disables the disagreement arm."""
    base = int(zf.argmax())
    sigma = float(zf.std(unbiased=False).clamp_min(1e-9))   # option-logit spread = the significance unit
    evidence = zf - zp                                       # per-option video contribution (prior contrast)
    f = torch.softmax(zf, dim=-1)
    plausible = f >= f.mean()                               # plausibility floor: never promote an implausible option
    if base == int(zp.argmax()):                            # video agrees with the prior
        scored = torch.where(plausible, evidence, torch.full_like(evidence, float("-inf")))
        cand = int(scored.argmax())
        if cand != base and float(evidence[cand] - evidence[base]) / sigma > 1.0:
            return cand
        return None
    if agree_only:                                          # disagreement arm disabled (uncalibrated)
        return None
    order = torch.argsort(zf, descending=True)              # video disagrees with the prior
    t1, t2 = int(order[0]), int(order[1])
    # The runner-up must clear the same plausibility floor as the agreement arm's candidate.
    if float(zf[t1] - zf[t2]) / sigma < 1.0 and float(evidence[t2]) > float(evidence[t1]) \
            and bool(plausible[t2]):
        return t2
    return None
