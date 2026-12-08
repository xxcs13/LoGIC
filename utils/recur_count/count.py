"""Recurrence-question parsing: which questions the scene-run count fires on, and the event phrase to score
(the count itself is segment.scene_run_count)."""
import re

# Recurrence-counting intent: "how many times / number of times / how often", or "how many|number of|
# total count of ... occurrences/instances/repetitions".
_RECUR = re.compile(
    r"how many times|number of times|how often"
    r"|(?:how many|number of|total count of)\s+(?:\w+\s+){0,2}?(?:occurrences?|instances?|repetitions?)",
    re.I)
# Ratio/rate look-alikes reuse the same head nouns without asking for a count: "times larger" compares
# magnitudes and "how often ... per" asks for a rate. Both are excluded on form.
_EXCLUDE = re.compile(
    r"times (more|as|the|bigger|larger|smaller|faster|slower|stronger|weaker|less|powerful|higher|"
    r"lower|greater|deeper|longer|shorter|heavier)|how often.*\bper\b", re.I)


def is_recurrence_count(question):
    """Whether `question` asks for a recurrence count: the occurrence-count paraphrase family minus the
    ratio/rate look-alikes."""
    q = question or ""
    if _EXCLUDE.search(q):
        return False
    return bool(_RECUR.search(q))


def event_phrase(question):
    """The recurring event to check per scene. A quoted event is taken verbatim; otherwise take
    the clause after 'how many times ... <does/do/did> X' or fall back to the post-'how many' span.
    A '.' terminates the phrase only before whitespace+uppercase or at end-of-string, so abbreviations
    like "No. 7" survive."""
    m = re.search(r"'([^']+)'", question)
    if m:
        return m.group(1)
    m = re.search(r"how many times\s+(?:do(?:es)?|did)?\s*(.+?)(?:\s+(?:appear|happen|occur)\w*\b|\?|\.(?=\s+[A-Z])|\.$)",
                  question, re.I)
    if m and len(m.group(1).strip()) > 2:
        return m.group(1).strip()
    m = re.search(r"how many\s+(.+?)(?:\?|\.(?=\s+[A-Z])|\.$)", question, re.I)
    return m.group(1).strip() if m else question
