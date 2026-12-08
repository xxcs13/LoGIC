"""Resolve each option of an ordering question into a permutation of a VLM-supplied event list, by
matching named events or by reading ordinal references as positions into the list. Selected by
--order_vlm_decompose.
"""
import re

_OPT_PREFIX = re.compile(r"^[A-E][\.\)]\s*")

# Circled digits are ordinal references like any other; the same 1-based reading applies.
_CIRCLED = {chr(0x2460 + i): i + 1 for i in range(10)}


def tidy_event(text):
    """Whitespace collapsed and trailing separator dropped, matching decompose.parse_order's normalization."""
    return re.sub(r"\s+", " ", str(text)).strip().rstrip(";.,")


def _by_name(option, events):
    """Order of the events named inside `option`, from where each one's text appears in it."""
    body = option.lower()
    at = {}
    for i, event in enumerate(events):
        norm = re.sub(r"[^a-z0-9 ]", " ", str(event).lower()).strip()
        pos = body.find(norm) if norm else -1
        if pos < 0:                                   # fall back to the event's content words in sequence
            words = [w for w in norm.split() if len(w) > 2]
            pos = body.find(" ".join(words)) if words else -1
        if pos < 0:
            return None
        at[i + 1] = pos
    if len(set(at.values())) != len(at):              # two events matched at one place -> ambiguous
        return None
    return tuple(sorted(at, key=lambda i: at[i]))


def _by_ordinal(option, n):
    """Order given by the option's ordinal references, read as 1-based positions into the event list."""
    body = _OPT_PREFIX.sub("", option.strip())
    circled = [_CIRCLED[c] for c in body if c in _CIRCLED]
    if len(circled) == n:
        return tuple(circled)
    digits = [int(x) for x in re.findall(r"\d+", body)]
    if len(digits) == n:
        return tuple(digits)
    letters = [ord(c) - 96 for c in re.findall(r"(?<![a-z])([a-e])(?![a-z])", body.lower())]
    if len(letters) == n:
        return tuple(letters)
    return None


def resolve_orderings(events, candidates, letters):
    """{option letter: (event id, ...)} for a decomposition, or None when any option fails to resolve
    into a full permutation of the event set."""
    if not events or len(candidates) != len(letters):
        return None
    ids = set(range(1, len(events) + 1))
    perms = {}
    for letter, cand in zip(letters, candidates):
        seq = _by_name(_OPT_PREFIX.sub("", cand.strip()), events) or _by_ordinal(cand, len(events))
        if seq is None or set(seq) != ids or len(seq) != len(events):
            return None
        perms[letter] = seq
    return perms


def build(llm_events, candidates, letters):
    """(events {id: text}, candidate_orderings) from a VLM event list, or (None, None) when the list is
    unusable or the options do not resolve — the same no-op contract as decompose.parse_order."""
    if not isinstance(llm_events, list) or len(llm_events) < 3:
        return None, None
    events = [tidy_event(e) for e in llm_events]
    if any(not e for e in events) or len(set(events)) != len(events):
        return None, None
    perms = resolve_orderings(events, candidates, letters)
    if not perms:
        return None, None
    return {i + 1: e for i, e in enumerate(events)}, perms
