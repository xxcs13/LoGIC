"""Decompose an ordering question into its enumerated events and candidate orderings.

Events are enumerated in the question stem (``(1)``/``(a)``/``①``) and referenced by index in the
options, or named directly in the options (arrow-separated, or comma/`;`/`、`-separated as a fallback).
"""
import re

_OPT_PREFIX = re.compile(r"^[A-E][\.\)]\s*")

# Circled digits ①..⑩ (U+2460..U+2469) — a common enumeration convention (stem and options).
_CIRCLED = {chr(0x2460 + i): i + 1 for i in range(10)}
_CIRC = "[①-⑩]"

# Guard: the question must explicitly ask for an ordering, even if its options happen to parse as one.
_ORDER_INTENT = re.compile(
    r"\b(order|sequence|sequential|arrange|chronological|chronology|first.*then|steps?)\b", re.I)


def is_ordering_question(question):
    return bool(_ORDER_INTENT.search(question or ""))


def _events_in_stem(question):
    """Events enumerated in the question stem -> ({event_id: text}, mode). mode in {num, alpha}."""
    segs = re.findall(r"\((\d+)\)\s*(.+?)(?=\(\d+\)|$)", question, re.S)
    if len(segs) >= 3:
        return {int(k): re.sub(r"\s+", " ", v).strip().rstrip(";.,") for k, v in segs}, "num", None
    segs = re.findall(r"\(([a-e])\)\s*(.+?)(?=\([a-e]\)|$)", question, re.S)
    if len(segs) >= 3:
        events = {i + 1: re.sub(r"\s+", " ", v).strip().rstrip(";.,") for i, (k, v) in enumerate(segs)}
        letter_to_id = {k: i + 1 for i, (k, _) in enumerate(segs)}
        return events, "alpha", letter_to_id
    # circled-digit enumeration in the stem (① ... ② ... ③ ...)
    segs = re.findall(rf"({_CIRC})\s*(.+?)(?={_CIRC}|$)", question, re.S)
    if len(segs) >= 3:
        return {_CIRCLED[k]: re.sub(r"\s+", " ", v).strip().rstrip(";.,") for k, v in segs}, "circled", None
    return None, None, None


def _perms_numeric(candidates, letters, n):
    out = {}
    for letter, cand in zip(letters, candidates):
        body = _OPT_PREFIX.sub("", cand.strip())
        seq = [int(x) for x in re.findall(r"\d+", body)]
        if len(seq) != n or set(seq) != set(range(1, n + 1)):
            return None
        out[letter] = tuple(seq)
    return out


def _perms_alpha(candidates, letters, letter_to_id):
    n = len(letter_to_id)
    out = {}
    for letter, cand in zip(letters, candidates):
        body = _OPT_PREFIX.sub("", cand.strip()).lower()
        seq = [letter_to_id[x] for x in re.findall(r"[a-e]", body) if x in letter_to_id]
        if len(seq) != n or len(set(seq)) != n:
            return None
        out[letter] = tuple(seq)
    return out


def _perms_circled(candidates, letters, n):
    """Options as circled-digit sequences (``A. ②①④③``) over the stem's ① events."""
    out = {}
    for letter, cand in zip(letters, candidates):
        seq = [_CIRCLED[c] for c in _OPT_PREFIX.sub("", cand.strip()) if c in _CIRCLED]
        if len(seq) != n or set(seq) != set(range(1, n + 1)):
            return None
        out[letter] = tuple(seq)
    return out


def _named_mode(candidates, letters):
    """Options directly name the events (arrow form preferred, comma/`;`/`、`-separated as fallback);
    event ids follow the first option's order."""
    def split(cand):
        body = _OPT_PREFIX.sub("", cand.strip()).rstrip(".")
        parts = [p.strip().lower() for p in re.split(r"\s*-+>\s*|→", body) if p.strip()]
        if len(parts) >= 3:                       # arrow form takes precedence
            return parts
        # No-arrow fallback: comma / ';' / Chinese comma, NOT 'and' — "breaded and fried" must stay
        # intact as one event. The strict shared-set==1 check below rejects mis-splits.
        return [p.strip().lower() for p in re.split(r"\s*[,;、]\s*", body) if p.strip()]

    seqs = {letter: split(cand) for letter, cand in zip(letters, candidates)}
    canonical = seqs[letters[0]]
    if canonical and all(re.fullmatch(r"[\d①-⑩\s]+", p) for p in canonical):
        return None, None                         # bare digit sequences are indices, not named events
    if len({frozenset(s) for s in seqs.values()}) != 1 or len(canonical) < 3 or len(set(canonical)) != len(canonical):
        return None, None
    name_to_id = {name: i + 1 for i, name in enumerate(canonical)}
    events = {i + 1: name for i, name in enumerate(canonical)}
    perms = {}
    for letter, seq in seqs.items():
        try:
            perms[letter] = tuple(name_to_id[name] for name in seq)
        except KeyError:
            return None, None
    return events, perms


def parse_order(question, candidates):
    """Return (events, candidate_orderings) for an ordering question, else (None, None).

    events             : {event_id (1..n): event_text}
    candidate_orderings: {option_letter: (event_id, ...)}  -- each option as a permutation of event ids

    Returns (None, None) when the question is not a clean N-event ordering (the method then no-ops).
    """
    if not is_ordering_question(question):
        return None, None
    letters = [c.strip()[:1] for c in candidates]
    events, mode, letter_to_id = _events_in_stem(question)
    if mode == "num":
        perms = _perms_numeric(candidates, letters, len(events))
        if perms:
            return events, perms
    elif mode == "alpha":
        perms = _perms_alpha(candidates, letters, letter_to_id)
        if perms:
            return events, perms
    elif mode == "circled":
        perms = _perms_circled(candidates, letters, len(events))
        if perms:
            return events, perms
    return _named_mode(candidates, letters)
