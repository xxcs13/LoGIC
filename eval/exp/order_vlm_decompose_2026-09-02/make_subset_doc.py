"""Build the durable record of order/recurrence subset accuracy across benchmarks, hosts and configs."""
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from utils.recur_count import is_recurrence_count
from utils.event_order.decompose import parse_order, is_ordering_question

OUT = "/share/mosaic/data/docs/order_recurrence_subset_accuracy.md"
MODELS = ["Qwen2-VL", "Qwen2.5-VL", "LLaVA-Video"]

# Deployed full-stack dumps, the generation the paper reports.
DEPLOY = {
    ("MLVU", "Qwen2.5-VL"): "eval/exp/final_mlvu_q25_2026-07-30/qwenvl25_7b/mlvu/output.json",
    ("MLVU", "Qwen2-VL"): "eval/exp/final_mlvu_q2vl_2026-07-30/qwenvl2_7b/mlvu/output.json",
    ("MLVU", "LLaVA-Video"): "eval/exp/lv_full_mlvu_2026-08-07/llava_video/mlvu/output.json",
    ("VideoMME", "Qwen2.5-VL"): "eval/exp/final_videomme_q25_2026-07-30/qwenvl25_7b/videomme/output.json",
    ("VideoMME", "Qwen2-VL"): "eval/exp/final_videomme_q2vl_2026-07-30/qwenvl2_7b/videomme/output.json",
    ("VideoMME", "LLaVA-Video"): "eval/exp/lv_full_videomme_2026-08-07/llava_video/videomme/output.json",
    ("LVB", "Qwen2.5-VL"): "eval/exp/final_lvb_q25_2026-07-30/qwenvl25_7b/lvb/output.json",
    ("LVB", "Qwen2-VL"): "eval/exp/final_lvb_q2vl_2026-07-30/qwenvl2_7b/lvb/output.json",
    ("LVB", "LLaVA-Video"): "eval/exp/lv_full_lvb_2026-08-07/llava_video/lvb/output.json",
}
# MLVU ablation ladder, configs confirmed from the run scripts and the structural fingerprint of each dump.
LADDER = {
    "Qwen2.5-VL": {
        "no methods": "eval/exp/mlvu_baseline_q25_2026-07-25/qwenvl25_7b/mlvu/output.json",
        "retrieval + decode": "eval/exp/abl_mlvu_retdec_q25_2026-07-25/qwenvl25_7b/mlvu/output.json",
        "full": "eval/exp/final_mlvu_q25_2026-07-30/qwenvl25_7b/mlvu/output.json"},
    "Qwen2-VL": {
        "no methods": "eval/exp/lad_mlvu_uniform_q2vl_2026-08-01/qwenvl2_7b/mlvu/output.json",
        "retrieval + decode": "eval/exp/lad_mlvu_retdec_q2vl_2026-08-11/qwenvl2_7b/mlvu/output.json",
        "full": "eval/exp/final_mlvu_q2vl_2026-07-30/qwenvl2_7b/mlvu/output.json"},
    "LLaVA-Video": {
        "no methods": "eval/exp/lv_base_mlvu_2026-08-07/llava_video/mlvu/output.json",
        "retrieval + decode": "eval/exp/lv_retdec_mlvu_2026-08-25/llava_video/mlvu/output.json",
        "full": "eval/exp/lv_full_mlvu_2026-08-07/llava_video/mlvu/output.json"},
}
TASKS = ["plotQA", "findNeedle", "ego", "count", "order", "anomaly_reco", "topic_reasoning"]


def load(p):
    return json.load(open(os.path.join("/share/mosaic", p)))


def intent_rows(d):
    return [r for r in d if is_ordering_question(r["question"])]


def supported_rows(d):
    return [r for r in intent_rows(d) if parse_order(r["question"], r["candidates"])[1]]


def recur_rows(d):
    return [r for r in d if is_recurrence_count(r["question"])]


def recur_supported(d):
    """Recurrence rows the count can actually answer: the options must carry numbers to map a count onto."""
    from utils.recur_count.aggregate import numeric_options
    return [r for r in recur_rows(d) if numeric_options(r["candidates"])]


def acc(rs, field="pred"):
    if not rs:
        return None
    c = sum(1 for r in rs if r.get(field) == r["answer"])
    return c, len(rs), 100 * c / len(rs)


def cell(a):
    return f"{a[0]}/{a[1]} = {a[2]:.1f}" if a else "n/a"


def main():
    L = []
    add = L.append
    add("# Order and recurrence subset accuracy — three hosts, three benchmarks\n")
    add("Numerator is the number of correct answers on the subset; denominator is the subset size. "
        "All numbers are read from the deployed full-stack dumps listed at the end.\n")

    add("## Two subset definitions, and which one applies\n")
    add("A question can be recognised as carrying a structure the operator targets without the operator "
        "being able to act on it, so each subset has two sizes:\n")
    add("- **intent** — the question reads as asking for that structure (`is_ordering_question` / "
        "`is_recurrence_count`).")
    add("- **supported** — of those, the ones the operator can turn into an answer: for ordering, the "
        "decomposer must yield events plus a full permutation per option (`parse_order`); for recurrence, "
        "the options must carry numbers for a count to map onto (`numeric_options`). This is the operator's "
        "actual firing scope, and it is the definition the paper's temporal-execution table uses.\n")
    sizes = []
    for b in ("MLVU", "VideoMME", "LVB"):
        d = load(DEPLOY[(b, "Qwen2.5-VL")])
        sizes.append((b, len(d), len(intent_rows(d)), len(supported_rows(d)),
                      len(recur_rows(d)), len(recur_supported(d))))
    add("| benchmark | pool | ordering (intent) | ordering (supported) | recurrence (intent) "
        "| recurrence (supported) |")
    add("|---|---|---|---|---|---|")
    for b, n, i, s, ri, rs in sizes:
        add(f"| {b} | {n} | {i} | {s} | {ri} | {rs} |")
    add("\nThe two coincide everywhere for recurrence, and on MLVU for ordering as well — MLVU's ordering "
        "rows are exactly the benchmark's own `order` category. The gap appears only for ordering outside "
        "MLVU: 55 of VideoMME's 144 and 7 of LVB's 23 intent rows are declined by the decomposer and never "
        "reach the operator. Ordering is the harder condition to meet because it needs the events *and* a "
        "complete option permutation, whereas a recurrence question's options are numeric by construction.\n")

    add("### MLVU by category\n")
    add("MLVU labels every question with a category, and the two operators map onto exactly two of them: "
        "the ordering subset is the `order` category and the recurrence subset is the `count` category, "
        "both in full. The remaining five categories are outside either operator's scope.\n")
    d = load(DEPLOY[("MLVU", "Qwen2.5-VL")])
    ords = {id(r) for r in supported_rows(d)}
    recs = {id(r) for r in recur_supported(d)}
    add("| category | questions | share of MLVU | targeted by |")
    add("|---|---|---|---|")
    total = len(d)
    for t in TASKS:
        rs = [r for r in d if r.get("task_type") == t]
        no = sum(1 for r in rs if id(r) in ords)
        nr = sum(1 for r in rs if id(r) in recs)
        marks = []
        for label, k in (("ordering", no), ("recurrence", nr)):
            if k:
                marks.append(label if k == len(rs) else f"{label} ({k} of {len(rs)})")
        add(f"| {t} | {len(rs)} | {100*len(rs)/total:.1f}% | {', '.join(marks) or '—'} |")
    add(f"| **total** | **{total}** | 100% | |\n")

    for label, rows_fn in (("supported", supported_rows), ("intent", intent_rows)):
        add(f"## Ordering accuracy — {label} subset\n")
        add("| benchmark | n | " + " | ".join(MODELS) + " |")
        add("|---|---|" + "---|" * len(MODELS))
        for b in ("MLVU", "VideoMME", "LVB"):
            cells, n = [], None
            for m in MODELS:
                rs = rows_fn(load(DEPLOY[(b, m)]))
                n = len(rs)
                cells.append(cell(acc(rs)))
            add(f"| {b} | {n} | " + " | ".join(cells) + " |")
        add("")

    add("## Recurrence accuracy\n")
    add("| benchmark | n | " + " | ".join(MODELS) + " |")
    add("|---|---|" + "---|" * len(MODELS))
    for b in ("MLVU", "VideoMME", "LVB"):
        cells, n = [], None
        for m in MODELS:
            rs = recur_rows(load(DEPLOY[(b, m)]))
            n = len(rs)
            cells.append(cell(acc(rs)))
        add(f"| {b} | {n} | " + " | ".join(cells) + " |")
    add("\n`--enable_recur_count` is off on VideoMME, so the VideoMME row is the semantic path's own score "
        "on recurrence-phrased questions, not an operator result.\n")

    add("## What the operators contribute on their own question types\n")
    add("Semantic is the answer before the operator (`pred_holistic`), temporal is the deployed answer, "
        "net is the change in correct answers. Both scopes are shown: the supported subset is what the "
        "operator can act on, while the intent subset additionally carries the rows it declines — on those "
        "the semantic answer stands, so widening the scope dilutes the same absolute gain over a larger "
        "denominator without changing it.\n")
    for scope, ofn, rfn in (("Supported subset", supported_rows, recur_supported),
                            ("Intent subset", intent_rows, recur_rows)):
        add(f"### {scope}\n")
        add("| benchmark | structure | n | model | semantic | temporal | net |")
        add("|---|---|---|---|---|---|---|")
        for b in ("MLVU", "VideoMME", "LVB"):
            for name, fn in (("ordering", ofn), ("recurrence", rfn)):
                for m in MODELS:
                    rs = fn(load(DEPLOY[(b, m)]))
                    if not rs or not any("pred_holistic" in r for r in rs):
                        continue
                    h, p = acc(rs, "pred_holistic"), acc(rs)
                    add(f"| {b} | {name} | {len(rs)} | {m} | {cell(h)} | {cell(p)} | {p[0]-h[0]:+d} |")
        add("")

    add("## MLVU by category — with no method, without the two operators, and full\n")
    add("`no methods` is the frozen host over uniform frames; `retrieval + decode` is the deployed stack "
        "with `--enable_event_order`, `--enable_recur_count` and `--order_concentrate` off; `full` is the "
        "deployed stack. The last column is what the two operators add.\n")
    for m in MODELS:
        arms = LADDER[m]
        data = {k: load(v) for k, v in arms.items()}
        add(f"### {m}\n")
        add("| category | n | no methods | retrieval + decode | full | operators add |")
        add("|---|---|---|---|---|---|")
        for t in TASKS:
            cs, cells, n = [], [], 0
            for k in ("no methods", "retrieval + decode", "full"):
                rs = [r for r in data[k] if r.get("task_type") == t]
                n = len(rs)
                a = acc(rs)
                cs.append(a[0] if a else 0)
                cells.append(f"{a[2]:.1f}" if a else "n/a")
            add(f"| {t} | {n} | " + " | ".join(cells) + f" | {cs[2]-cs[1]:+d} |")
        cs = [acc(data[k])[0] for k in ("no methods", "retrieval + decode", "full")]
        n = len(data["full"])
        add(f"| **overall** | {n} | **{100*cs[0]/n:.2f}** | **{100*cs[1]/n:.2f}** | "
            f"**{100*cs[2]/n:.2f}** | **{cs[2]-cs[1]:+d}** |\n")

    add("## Operator routing per benchmark\n")
    add("Confirmed from the `--mosaic` expansion in `utils/config.py`, from the run scripts under "
        "`ablation/scripts/`, and from the `override_by` composition of each dump.\n")
    add("| benchmark | event_order | recur_count | order_concentrate |")
    add("|---|---|---|---|")
    add("| MLVU | on | on | on |")
    add("| VideoMME | on | off | off |")
    add("| LVB | on | on | off |")
    add("\nLVB has no `--mosaic` branch; its stack is the explicit flag union in the run script.\n")

    add("## Dumps these numbers come from\n")
    add("| benchmark | model | dump |")
    add("|---|---|---|")
    for (b, m), p in sorted(DEPLOY.items()):
        add(f"| {b} | {m} | `{p}` |")
    add("\n| MLVU ladder arm | model | dump |")
    add("|---|---|---|")
    for m in MODELS:
        for k, p in LADDER[m].items():
            add(f"| {k} | {m} | `{p}` |")
    add("")

    body = "\n".join(L) + "\n"
    with open(OUT, "w") as f:
        f.write(body)
    print(f"[done] {OUT} ({len(body)/1024:.1f} KB)")


if __name__ == "__main__":
    main()
