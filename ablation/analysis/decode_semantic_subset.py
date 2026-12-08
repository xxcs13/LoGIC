"""Shared row scope for Module II decoder diagnostics."""

from utils.event_order import parse_order
from utils.recur_count import is_recurrence_count, numeric_options


def has_supported_temporal_structure(row):
    """Whether the question and options activate a supported temporal structure."""
    question = row.get("question", "")
    candidates = row.get("candidates") or []
    _, orderings = parse_order(question, candidates)
    recurrence = is_recurrence_count(question) and bool(numeric_options(candidates))
    return bool(orderings) or recurrence


def is_semantic_decision_row(row):
    """Whether a row has decoder logits and belongs to the semantic decision subset."""
    return (
        row.get("z_full") is not None
        and row.get("z_prior") is not None
        and not has_supported_temporal_structure(row)
    )
