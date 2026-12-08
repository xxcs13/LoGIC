"""
0-GPU full-pool dump analysis: counting-type question mass on VideoMME, and
deployed-stack accuracy on that mass, for both backbones (Qwen2.5-VL, Qwen2-VL).

READ-ONLY on dumps. CPU-only, single process, light memory.

Classification is by QUESTION TEXT (and, for the numeric-options subset,
candidate option text) ONLY -- never by answer/pred/correctness. This is
aggregate capability analysis, not wrong-row mining.
"""
import json
import re
from collections import Counter, defaultdict

DUMPS = {
    "qwen25vl": "/share/LoGIC/eval/exp/videomme_own_baseline_qwen25vl_2026-07-18/qwenvl25_7b/videomme/output.json",
    "qwen2vl": "/share/LoGIC/eval/exp/videomme_own_baseline_qwen2vl_2026-07-18/qwenvl2_7b/videomme/output.json",
}

OUT_REPORT = "/share/LoGIC/eval/exp/vmme_count_mass_2026-07-20/report.md"


def load(path):
    with open(path) as f:
        data = json.load(f)
    # Spec says "load and concatenate all cuda:*.json"; these dumps are already
    # flat per-run lists (no cuda:* shard files present in these dirs), so we
    # just load the single output.json per backbone.
    assert isinstance(data, list)
    return data


def dedup(rows):
    """Dedup on (video_name, question), keeping first occurrence."""
    seen = set()
    out = []
    for r in rows:
        key = (r["video_name"], r["question"])
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
    return out


# ---------------------------------------------------------------------------
# Counting-type classification (question text only)
# ---------------------------------------------------------------------------

COUNT_PATTERNS = [
    r"\bhow many times\b",
    r"\bhow many\b",
    r"\bhow often\b",
    r"\bnumber of\b",
    r"\bcount of\b",
]
COUNT_RE = re.compile("|".join(COUNT_PATTERNS), re.IGNORECASE)


def is_counting_question(q):
    return bool(COUNT_RE.search(q))


# Numeric-options subset: candidates predominantly bare numerals.
# A candidate is "bare numeral" if, after stripping the leading "A. " style
# label and surrounding punctuation/whitespace, what's left is essentially a
# number (allowing things like "3", "3 times", "twice", "~10", "10-15").
LETTER_PREFIX_RE = re.compile(r"^\s*[A-Za-z]\s*[\.\):]\s*")
NUMERAL_CORE_RE = re.compile(
    r"^(about\s+|approximately\s+|~\s*)?"
    r"(\d+(\.\d+)?(\s*-\s*\d+(\.\d+)?)?|\d+\s*(times?|x)?|once|twice|thrice|"
    r"zero|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|dozen)\s*(times?)?\.?\s*$",
    re.IGNORECASE,
)


def strip_label(cand):
    return LETTER_PREFIX_RE.sub("", cand).strip()


def is_bare_numeral_option(cand):
    core = strip_label(cand)
    return bool(NUMERAL_CORE_RE.match(core))


def numeric_options_predominant(candidates, frac_threshold=0.75):
    if not candidates:
        return False
    n_num = sum(is_bare_numeral_option(c) for c in candidates)
    return (n_num / len(candidates)) >= frac_threshold


# ---------------------------------------------------------------------------
# Recurrence vs static sub-split (question text heuristics)
# ---------------------------------------------------------------------------

RECURRENCE_RE = re.compile(
    r"\bhow many times\b|\bhow often\b|\bnumber of times\b",
    re.IGNORECASE,
)

# Static/object-count cues: "how many <plural noun>" without "times"/"often",
# e.g. "how many people", "how many cars", "number of X" (X a noun, not an event)
STATIC_HINT_RE = re.compile(
    r"\bhow many\b(?!.*\btimes\b)|\bnumber of\b(?!.*\btimes\b)",
    re.IGNORECASE,
)


def classify_recurrence_static(q):
    if RECURRENCE_RE.search(q):
        return "recurrence"
    if STATIC_HINT_RE.search(q):
        return "static"
    # counting question that matched only "how often" etc but not captured above
    return "other_counting"


def extract_numeric_spans(candidates):
    """Return list of numeric tokens found across a row's candidates."""
    spans = []
    for c in candidates:
        core = strip_label(c)
        nums = re.findall(r"\d+(?:\.\d+)?", core)
        spans.extend(float(n) for n in nums)
    return spans


def acc(rows, pred_field):
    """Accuracy of rows[pred_field] == rows['answer']; skips rows missing pred."""
    n = 0
    correct = 0
    for r in rows:
        p = r.get(pred_field)
        if p is None:
            continue
        n += 1
        if p == r["answer"]:
            correct += 1
    return correct, n, (correct / n if n else float("nan"))


def main():
    lines = []
    def emit(s=""):
        print(s)
        lines.append(s)

    emit("# VideoMME counting-type question mass and deployed-stack accuracy")
    emit()
    emit("0-GPU full-pool dump analysis. Classification by QUESTION TEXT (and, for the")
    emit("numeric-options subset, candidate TEXT) only -- never by answer/pred/correctness.")
    emit()

    raw = {}
    ddup = {}
    for name, path in DUMPS.items():
        rows = load(path)
        d = dedup(rows)
        raw[name] = rows
        ddup[name] = d
        emit(f"## Load: {name}")
        emit(f"- path: `{path}`")
        emit(f"- N before dedup: {len(rows)}")
        emit(f"- N after dedup on (video_name, question): {len(d)}")
        emit()

    # Verify identical (video_name, question) sets across backbones
    keys25 = set((r["video_name"], r["question"]) for r in ddup["qwen25vl"])
    keys2 = set((r["video_name"], r["question"]) for r in ddup["qwen2vl"])
    emit("## Cross-backbone row-set identity check")
    emit(f"- qwen25vl unique (video,question) keys: {len(keys25)}")
    emit(f"- qwen2vl unique (video,question) keys: {len(keys2)}")
    emit(f"- identical sets: {keys25 == keys2}")
    if keys25 != keys2:
        emit(f"  - only in qwen25vl: {len(keys25 - keys2)}")
        emit(f"  - only in qwen2vl: {len(keys2 - keys25)}")
    emit()

    # Build index by key for qwen2vl to align with qwen25vl for both-wrong analysis
    idx2 = {(r["video_name"], r["question"]): r for r in ddup["qwen2vl"]}

    # Classify counting-type on qwen25vl (question text is backbone-independent;
    # but we verify below that classification counts match on the other backbone too)
    for name in DUMPS:
        for r in ddup[name]:
            r["_is_counting"] = is_counting_question(r["question"])
            r["_numeric_opts"] = numeric_options_predominant(r["candidates"])

    n_count_25 = sum(r["_is_counting"] for r in ddup["qwen25vl"])
    n_count_2 = sum(r["_is_counting"] for r in ddup["qwen2vl"])
    emit("## 1. Counting-type question mass")
    emit()
    emit(f"- Counting-type rows (qwen25vl dump): {n_count_25} / {len(ddup['qwen25vl'])} "
         f"({100*n_count_25/len(ddup['qwen25vl']):.2f}%)")
    emit(f"- Counting-type rows (qwen2vl dump): {n_count_2} / {len(ddup['qwen2vl'])} "
         f"({100*n_count_2/len(ddup['qwen2vl']):.2f}%)")
    # verify identical sets of counting rows across backbones
    count_keys_25 = set((r["video_name"], r["question"]) for r in ddup["qwen25vl"] if r["_is_counting"])
    count_keys_2 = set((r["video_name"], r["question"]) for r in ddup["qwen2vl"] if r["_is_counting"])
    emit(f"- Identical counting-row sets across backbones: {count_keys_25 == count_keys_2}")
    emit()

    emit("### By task_type (short/medium/long), qwen25vl dump")
    emit()
    emit("| task_type | N total | N counting | % counting |")
    emit("|---|---|---|---|")
    by_tt_total = Counter(r["task_type"] for r in ddup["qwen25vl"])
    by_tt_count = Counter(r["task_type"] for r in ddup["qwen25vl"] if r["_is_counting"])
    for tt in ["short", "medium", "long"]:
        tot = by_tt_total[tt]
        c = by_tt_count[tt]
        emit(f"| {tt} | {tot} | {c} | {100*c/tot:.2f}% |")
    emit()

    emit("### By task_type, qwen2vl dump (should match)")
    emit()
    emit("| task_type | N total | N counting | % counting |")
    emit("|---|---|---|---|")
    by_tt_total2 = Counter(r["task_type"] for r in ddup["qwen2vl"])
    by_tt_count2 = Counter(r["task_type"] for r in ddup["qwen2vl"] if r["_is_counting"])
    for tt in ["short", "medium", "long"]:
        tot = by_tt_total2[tt]
        c = by_tt_count2[tt]
        emit(f"| {tt} | {tot} | {c} | {100*c/tot:.2f}% |")
    emit()

    # numeric-options-predominant subset (reported separately, uses options not answer)
    n_numopt_25 = sum(r["_numeric_opts"] for r in ddup["qwen25vl"])
    n_numopt_2 = sum(r["_numeric_opts"] for r in ddup["qwen2vl"])
    n_numopt_and_count_25 = sum(r["_numeric_opts"] and r["_is_counting"] for r in ddup["qwen25vl"])
    n_numopt_not_count_25 = sum(r["_numeric_opts"] and not r["_is_counting"] for r in ddup["qwen25vl"])
    emit("### Numeric-options-predominant subset (candidates are predominantly bare numerals)")
    emit()
    emit("Reported separately since this classification uses candidate OPTION text, not the")
    emit("question text and not the answer.")
    emit()
    emit(f"- qwen25vl: {n_numopt_25} rows with predominantly-numeric options "
         f"({100*n_numopt_25/len(ddup['qwen25vl']):.2f}%)")
    emit(f"- qwen2vl: {n_numopt_2} rows with predominantly-numeric options "
         f"({100*n_numopt_2/len(ddup['qwen2vl']):.2f}%)")
    emit(f"- of qwen25vl numeric-options rows: {n_numopt_and_count_25} overlap with "
         f"counting-type questions, {n_numopt_not_count_25} do not (numeric options but "
         f"question text didn't match counting patterns -- e.g. duration/measurement questions)")
    emit()

    # -----------------------------------------------------------------
    # 2. Accuracy at each stage, counting vs non-counting, both backbones
    # -----------------------------------------------------------------
    emit("## 2. Accuracy by stage: counting vs non-counting rows")
    emit()
    for name in DUMPS:
        rows = ddup[name]
        count_rows = [r for r in rows if r["_is_counting"]]
        noncount_rows = [r for r in rows if not r["_is_counting"]]
        emit(f"### {name}")
        emit()
        emit("| subset | N | pred_base acc | pred_holistic acc | pred (final) acc |")
        emit("|---|---|---|---|---|")
        for label, rs in [("counting", count_rows), ("non-counting", noncount_rows)]:
            cb, nb, ab = acc(rs, "pred_base")
            ch, nh, ah = acc(rs, "pred_holistic")
            cf, nf, af = acc(rs, "pred")
            emit(f"| {label} | {len(rs)} | {cb}/{nb} = {100*ab:.2f}% | "
                 f"{ch}/{nh} = {100*ah:.2f}% | {cf}/{nf} = {100*af:.2f}% |")
        emit()

    # -----------------------------------------------------------------
    # 3. Wrong-at-final counting rows: Q2.5 wrong, Q2VL wrong, both wrong
    # -----------------------------------------------------------------
    emit("## 3. Counting rows wrong at final pred (diagnostic mass only)")
    emit()
    count_rows_25 = [r for r in ddup["qwen25vl"] if r["_is_counting"]]
    n_wrong_25 = sum(1 for r in count_rows_25 if r["pred"] != r["answer"])
    n_wrong_2 = 0
    n_both_wrong = 0
    matched = 0
    for r in count_rows_25:
        key = (r["video_name"], r["question"])
        r2 = idx2.get(key)
        if r2 is None:
            continue
        matched += 1
        w25 = r["pred"] != r["answer"]
        w2 = r2["pred"] != r2["answer"]
        if w2:
            n_wrong_2 += 1
        if w25 and w2:
            n_both_wrong += 1
    emit(f"- N counting rows: {len(count_rows_25)} (matched across backbones: {matched})")
    emit(f"- wrong on qwen25vl: {n_wrong_25} / {len(count_rows_25)} "
         f"({100*n_wrong_25/len(count_rows_25):.2f}%)")
    emit(f"- wrong on qwen2vl: {n_wrong_2} / {matched} ({100*n_wrong_2/matched:.2f}%)")
    emit(f"- wrong on BOTH: {n_both_wrong} / {matched} ({100*n_both_wrong/matched:.2f}%)")
    emit()

    # -----------------------------------------------------------------
    # 4. Recurrence vs static sub-split
    # -----------------------------------------------------------------
    emit("## 4. Sub-split: recurrence (event) counting vs static (object) counting")
    emit()
    emit("Heuristic: `recurrence` if question matches /how many times|how often|number of times/i;")
    emit("`static` if it matches /how many|number of/ without \"times\"; else `other_counting`")
    emit("(e.g. \"how often\" already captured by recurrence; catch-all for edge phrasing).")
    emit()

    for name in DUMPS:
        rows = ddup[name]
        count_rows = [r for r in rows if r["_is_counting"]]
        for r in count_rows:
            r["_subsplit"] = classify_recurrence_static(r["question"])
        dist = Counter(r["_subsplit"] for r in count_rows)
        emit(f"### {name}: sub-split distribution")
        emit()
        emit("| sub-split | N | pred_base acc | pred_holistic acc | pred (final) acc |")
        emit("|---|---|---|---|---|")
        for sub in ["recurrence", "static", "other_counting"]:
            rs = [r for r in count_rows if r["_subsplit"] == sub]
            if not rs:
                emit(f"| {sub} | 0 | - | - | - |")
                continue
            cb, nb, ab = acc(rs, "pred_base")
            ch, nh, ah = acc(rs, "pred_holistic")
            cf, nf, af = acc(rs, "pred")
            emit(f"| {sub} | {len(rs)} | {100*ab:.2f}% | {100*ah:.2f}% | {100*af:.2f}% |")
        emit()

    # Example questions (use qwen25vl dump; question text is backbone-independent)
    count_rows_25 = [r for r in ddup["qwen25vl"] if r["_is_counting"]]
    for r in count_rows_25:
        r["_subsplit"] = classify_recurrence_static(r["question"])
    recur_examples = [r["question"] for r in count_rows_25 if r["_subsplit"] == "recurrence"][:10]
    static_examples = [r["question"] for r in count_rows_25 if r["_subsplit"] == "static"][:10]
    other_examples = [r["question"] for r in count_rows_25 if r["_subsplit"] == "other_counting"][:10]

    emit("### 10 example questions: recurrence sub-split")
    emit()
    for q in recur_examples:
        emit(f"- {q}")
    emit()
    emit("### 10 example questions: static sub-split")
    emit()
    for q in static_examples:
        emit(f"- {q}")
    emit()
    if other_examples:
        emit("### examples: other_counting (uncaptured by recurrence/static heuristics)")
        emit()
        for q in other_examples:
            emit(f"- {q}")
        emit()

    # -----------------------------------------------------------------
    # 5. Numeric spans in options for recurrence subset
    # -----------------------------------------------------------------
    emit("## 5. Numeric spans in candidate options, recurrence subset")
    emit()
    recur_rows = [r for r in count_rows_25 if r["_subsplit"] == "recurrence"]
    all_spans = []
    for r in recur_rows:
        spans = extract_numeric_spans(r["candidates"])
        all_spans.extend(spans)
    if all_spans:
        all_spans_sorted = sorted(all_spans)
        n = len(all_spans_sorted)
        emit(f"- N recurrence rows: {len(recur_rows)}; N numeric option-tokens extracted: {n}")
        emit(f"- min: {all_spans_sorted[0]}, max: {all_spans_sorted[-1]}, "
             f"median: {all_spans_sorted[n//2]}, mean: {sum(all_spans)/n:.2f}")
        buckets = Counter()
        for v in all_spans:
            if v <= 5:
                buckets["0-5"] += 1
            elif v <= 10:
                buckets["6-10"] += 1
            elif v <= 20:
                buckets["11-20"] += 1
            elif v <= 50:
                buckets["21-50"] += 1
            else:
                buckets["50+"] += 1
        emit()
        emit("| bucket | N option-tokens |")
        emit("|---|---|")
        for b in ["0-5", "6-10", "11-20", "21-50", "50+"]:
            emit(f"| {b} | {buckets[b]} |")
    else:
        emit("- No numeric tokens extracted from recurrence-subset candidates "
             "(options may be free-text, non-numeric).")
    emit()
    # Also report how many recurrence rows have their options predominantly-numeric
    n_recur_numopt = sum(r["_numeric_opts"] for r in recur_rows)
    emit(f"- Of {len(recur_rows)} recurrence rows, {n_recur_numopt} "
         f"({100*n_recur_numopt/len(recur_rows) if recur_rows else 0:.2f}%) have "
         f"predominantly bare-numeral options.")
    emit()

    with open(OUT_REPORT, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nReport written to {OUT_REPORT}")


if __name__ == "__main__":
    main()
