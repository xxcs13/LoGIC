"""Strict-superset gate: override the holistic VLM answer only when the grounded order is trustworthy."""
from .aggregate import min_separation


def order_link(dists, order):
    """MIN over adjacent pairs of the derived order of P(pair correctly ordered), from each event's
    localization distribution over the time-ordered frame rows."""
    import torch
    link = 1.0
    for a, b in zip(order[:-1], order[1:]):
        pi, pj = dists[a], dists[b]
        tail = 1.0 - torch.cumsum(pj, 0)                       # tail[t] = P(tau_j > t)
        link = min(link, float((pi[:-1] * tail[:-1]).sum()))
    return link


def should_override_link(grounded_pred, holistic_pred, link, positions=None):
    """Override only when grounded_pred is decisive (non-None, disagrees with holistic_pred) and link > 0.5.
    With `positions`, additionally require strictly ordered timestamps (min adjacent gap > 0)."""
    if grounded_pred is None or grounded_pred == holistic_pred or link <= 0.5:
        return False
    if positions is not None and min_separation(positions) <= 0:
        return False
    return True
