"""Deterministic aggregation: map a code-computed count to the nearest numeric MC option."""
import re

_WORD = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
         "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "no": 0, "none": 0, "once": 1, "twice": 2}


def option_value(candidate):
    """Numeric value of an option ('B. 3.' -> 3, 'A. Twice' -> 2), else None."""
    body = re.sub(r"^[A-E][\.\)]\s*", "", candidate.strip()).lower()
    m = re.search(r"\b(\d+)\b", body)
    if m:
        return int(m.group(1))
    for w, v in _WORD.items():
        if re.search(rf"\b{w}\b", body):
            return v
    return None


def numeric_options(candidates):
    """{letter: value} for options that parse as a number."""
    out = {}
    for c in candidates:
        v = option_value(c)
        if v is not None:
            out[c.strip()[:1]] = v
    return out


def count_to_letter(count, candidates):
    """Letter of the numeric option closest to `count` (ties -> larger value). None if no numeric options."""
    no = numeric_options(candidates)
    if count is None or not no:
        return None
    return min(no, key=lambda L: (abs(no[L] - count), -no[L]))
