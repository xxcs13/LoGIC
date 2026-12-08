"""utils.event_order — Grounded Event Ordering (flag-gated, training-free)."""
from .decompose import parse_order
from .vlm_decompose import build as vlm_build, resolve_orderings
from .localize import localize_events
from .aggregate import kendall_tau, derived_order, min_separation, match_candidate
from .gate import order_link, should_override_link

__all__ = [
    "parse_order", "vlm_build", "resolve_orderings",
    "localize_events",
    "kendall_tau", "derived_order", "min_separation", "match_candidate",
    "order_link", "should_override_link",
    "DEPLOYED",
]

# Tasks whose deployed stack includes this module, mapped to the flags it contributes there.
# A task absent from the table runs without this module.
DEPLOYED = {
    "videomme": ("enable_event_order",),
    "mlvu":     ("enable_event_order", "order_concentrate"),
    "lvb":      ("enable_event_order",),
}
