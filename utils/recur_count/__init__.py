"""utils.recur_count — Recurrence Scene-Run Count (flag-gated, training-free, 0-VLM)."""
from .segment import scene_bounds_from_emb, scene_run_count
from .count import is_recurrence_count, event_phrase
from .aggregate import option_value, numeric_options, count_to_letter

__all__ = [
    "scene_bounds_from_emb", "scene_run_count",
    "is_recurrence_count", "event_phrase",
    "option_value", "numeric_options", "count_to_letter",
    "DEPLOYED",
]

# Tasks whose deployed stack includes this module, mapped to the flags it contributes there.
# A task absent from the table runs without this module.
DEPLOYED = {
    "videomme": ("enable_recur_count",),
    "mlvu":     ("enable_recur_count",),
    "lvb":      ("enable_recur_count",),
}
