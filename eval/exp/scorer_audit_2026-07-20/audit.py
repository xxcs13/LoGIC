#!/usr/bin/env python3
"""0-GPU read-only audit of the mosaic_rag.py result-scorer containment test.

Scorer under audit (mosaic_rag.py, result-computation block):
    item['answer'] in item['pred'] or item['pred'] in item['answer']

For each dump: dedup keep-first on (video_name, question) [same identity mosaic_rag.py
itself dedups on before scoring], then report:
  1. len(pred) / len(answer) distribution -- are they always single letters A-D?
  2. false positives: pred != answer but containment scores it correct
     false negatives: pred == answer but containment scores it WRONG (should not exist,
     since equal strings always satisfy `x in x`)
  3. rows with empty / None / multi-char pred
  4. whether replacing containment with exact `pred == answer` changes overall / per-task_type
     accuracy for each dump, with deltas.

CPU-only, read-only. No model/GPU code touched.
"""
import json
import os
from collections import Counter, defaultdict

DUMPS = {
    "mlvu_own_baseline_2026-07-17/qwenvl25_7b/mlvu": "eval/exp/mlvu_own_baseline_2026-07-17/qwenvl25_7b/mlvu/output.json",
    "videomme_own_baseline_qwen25vl_2026-07-18/qwenvl25_7b/videomme": "eval/exp/videomme_own_baseline_qwen25vl_2026-07-18/qwenvl25_7b/videomme/output.json",
    "videomme_own_baseline_qwen2vl_2026-07-18/qwenvl2_7b/videomme": "eval/exp/videomme_own_baseline_qwen2vl_2026-07-18/qwenvl2_7b/videomme/output.json",
}

REPO_ROOT = "/share/LoGIC"


def load_dedup(path):
    with open(path) as f:
        data = json.load(f)
    seen = set()
    deduped = []
    n_dropped = 0
    for item in data:
        k = (item.get("video_name"), item.get("question"))
        if k in seen:
            n_dropped += 1
            continue
        seen.add(k)
        deduped.append(item)
    return data, deduped, n_dropped


def containment_correct(pred, answer):
    return (answer in pred) or (pred in answer)


def safe_str(x):
    return x if isinstance(x, str) else x


def audit_dump(name, path):
    raw, rows, n_dropped = load_dedup(path)

    report = {}
    report["n_raw"] = len(raw)
    report["n_deduped"] = len(rows)
    report["n_dup_dropped"] = n_dropped

    # (1) length distributions
    pred_len_counter = Counter()
    answer_len_counter = Counter()
    non_single_letter_pred = []
    non_single_letter_answer = []
    valid_letters = set("ABCD")

    for item in rows:
        pred = item.get("pred")
        answer = item.get("answer")
        plen = len(pred) if isinstance(pred, str) else (-1 if pred is None else -2)
        alen = len(answer) if isinstance(answer, str) else (-1 if answer is None else -2)
        pred_len_counter[plen] += 1
        answer_len_counter[alen] += 1
        if not (isinstance(pred, str) and len(pred) == 1 and pred in valid_letters):
            non_single_letter_pred.append({
                "video_name": item.get("video_name"),
                "question": item.get("question"),
                "pred": pred,
                "answer": answer,
                "task_type": item.get("task_type"),
            })
        if not (isinstance(answer, str) and len(answer) == 1 and answer in valid_letters):
            non_single_letter_answer.append({
                "video_name": item.get("video_name"),
                "question": item.get("question"),
                "pred": pred,
                "answer": answer,
                "task_type": item.get("task_type"),
            })

    report["pred_len_dist"] = dict(sorted(pred_len_counter.items()))
    report["answer_len_dist"] = dict(sorted(answer_len_counter.items()))
    report["non_single_letter_pred_rows"] = non_single_letter_pred
    report["non_single_letter_answer_rows"] = non_single_letter_answer

    # (2) false positives / false negatives under containment vs strict identity
    false_positives = []  # pred != answer but containment says correct
    false_negatives = []  # pred == answer but containment says WRONG (should be impossible)
    empty_none_multi_pred_rows = []

    for item in rows:
        pred = item.get("pred")
        answer = item.get("answer")

        pred_s = pred if isinstance(pred, str) else ("" if pred is None else str(pred))
        answer_s = answer if isinstance(answer, str) else ("" if answer is None else str(answer))

        cont_correct = containment_correct(pred_s, answer_s)
        exact_correct = (pred == answer)

        if (not exact_correct) and cont_correct:
            false_positives.append({
                "video_name": item.get("video_name"),
                "question": item.get("question"),
                "task_type": item.get("task_type"),
                "pred": pred,
                "answer": answer,
            })
        if exact_correct and (not cont_correct):
            false_negatives.append({
                "video_name": item.get("video_name"),
                "question": item.get("question"),
                "task_type": item.get("task_type"),
                "pred": pred,
                "answer": answer,
            })

        # (3) empty/None/multi-char pred
        is_empty_none_multi = (pred is None) or (isinstance(pred, str) and len(pred) != 1) or (not isinstance(pred, (str, type(None))))
        if is_empty_none_multi:
            empty_none_multi_pred_rows.append({
                "video_name": item.get("video_name"),
                "question": item.get("question"),
                "task_type": item.get("task_type"),
                "pred": pred,
                "answer": answer,
            })

    report["false_positives"] = false_positives
    report["false_negatives"] = false_negatives
    report["empty_none_multi_pred_rows"] = empty_none_multi_pred_rows

    # (4) overall / per-task_type accuracy: containment vs exact
    def score(rows, scorer):
        by_type = defaultdict(lambda: [0, 0])  # correct, total
        overall = [0, 0]
        for item in rows:
            pred = item.get("pred")
            answer = item.get("answer")
            pred_s = pred if isinstance(pred, str) else ("" if pred is None else str(pred))
            answer_s = answer if isinstance(answer, str) else ("" if answer is None else str(answer))
            if scorer == "containment":
                c = containment_correct(pred_s, answer_s)
            else:
                c = (pred == answer)
            tt = item.get("task_type")
            by_type[tt][1] += 1
            overall[1] += 1
            if c:
                by_type[tt][0] += 1
                overall[0] += 1
        acc_by_type = {tt: v[0] / v[1] for tt, v in by_type.items()}
        acc_overall = overall[0] / overall[1] if overall[1] else float("nan")
        return acc_overall, acc_by_type, dict(by_type)

    cont_overall, cont_by_type, cont_counts = score(rows, "containment")
    exact_overall, exact_by_type, exact_counts = score(rows, "exact")

    report["containment_overall"] = cont_overall
    report["exact_overall"] = exact_overall
    report["overall_delta"] = exact_overall - cont_overall

    per_type_delta = {}
    all_types = set(cont_by_type) | set(exact_by_type)
    for tt in sorted(all_types, key=lambda x: (x is None, x)):
        c = cont_by_type.get(tt, float("nan"))
        e = exact_by_type.get(tt, float("nan"))
        per_type_delta[tt] = {
            "containment_acc": c,
            "exact_acc": e,
            "delta": e - c,
            "n": cont_counts.get(tt, exact_counts.get(tt, [0, 0]))[1] if tt in cont_counts else exact_counts.get(tt, [0, 0])[1],
        }
    report["per_task_type"] = per_type_delta

    return report


def main():
    out_dir = os.path.join(REPO_ROOT, "eval/exp/scorer_audit_2026-07-20")
    os.makedirs(out_dir, exist_ok=True)

    full_report = {}
    for name, rel_path in DUMPS.items():
        path = os.path.join(REPO_ROOT, rel_path)
        full_report[name] = audit_dump(name, path)

    with open(os.path.join(out_dir, "audit_raw.json"), "w") as f:
        json.dump(full_report, f, indent=2)

    print(json.dumps(
        {k: {kk: vv for kk, vv in v.items() if kk not in (
            "non_single_letter_pred_rows", "non_single_letter_answer_rows",
            "false_positives", "false_negatives", "empty_none_multi_pred_rows",
        )} for k, v in full_report.items()},
        indent=2,
    ))


if __name__ == "__main__":
    main()
