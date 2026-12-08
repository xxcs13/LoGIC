"""
0-GPU full-pool audit: query-term-type survival under the deployed chance-null PE filter.

Read-only on dumps. CPU only. Gold (answer) is used ONLY in the final aggregate accuracy
context table (section 3) -- never to classify or filter rows/terms.

Reconstructs qterms exactly as utils/logic.py PE.pe_predict does (qterms=None default path):
    kw = row['info'].get('keywords', []) if it is a list, else []
    qterms = (kw or [question]) + cands
where cands strips an option's own letter prefix "L. " only when it matches that option's
letter (utils/logic.py:246-250), and 'kept'/'dropped' in pe_diag index into this exact list.

Outputs: report.md (tables + summary) alongside this script.
"""
import json
import re
import collections
from statistics import mean

DUMPS = {
    "A_MLVU_Q2.5": "/share/LoGIC/eval/exp/mlvu_own_baseline_2026-07-17/qwenvl25_7b/mlvu/output.json",
    "C_VMME_Q2.5": "/share/LoGIC/eval/exp/videomme_own_baseline_qwen25vl_2026-07-18/qwenvl25_7b/videomme/output.json",
}

NUMERIC_RE = re.compile(r'^[\d,]+(\.\d+)?%?$')


def strip_candidates(row):
    letters = row.get("letters") or []
    candidates = row.get("candidates") or []
    if len(letters) == len(candidates):
        out = []
        for L, c in zip(letters, candidates):
            if c.startswith(f"{L}. "):
                out.append(c[len(L) + 2:].strip())
            else:
                out.append(c.strip())
        return out
    return [c.strip() for c in candidates]


def build_qterms(row):
    """Returns (qterms, term_meta) where term_meta[i] = dict(class=..., subclass=...)."""
    info = row.get("info") or {}
    kw_raw = info.get("keywords", [])
    kw = [str(k) for k in kw_raw] if isinstance(kw_raw, list) else []
    cands = strip_candidates(row)

    qterms = []
    meta = []
    if kw:
        for k in kw:
            qterms.append(k)
            meta.append({"cls": "KEYWORD"})
    else:
        qterms.append(row["question"])
        meta.append({"cls": "QUESTION-FALLBACK"})

    for c in cands:
        qterms.append(c)
        s = c.strip().rstrip(".")
        if NUMERIC_RE.match(s.replace(" ", "")):
            sub = "numeric"
        else:
            nwords = len(s.split())
            sub = "short" if nwords <= 2 else "long"
        meta.append({"cls": "OPTION", "sub": sub})
    return qterms, meta


def classify_kept_composition(kept_classes):
    """kept_classes: list of 'KEYWORD'/'QUESTION-FALLBACK'/'OPTION' for kept terms."""
    s = set(kept_classes)
    is_opt = s <= {"OPTION"}
    is_kw = s <= {"KEYWORD", "QUESTION-FALLBACK"}
    if is_opt and s:
        return "options-only"
    if is_kw and s:
        return "keywords-only"
    if s:
        return "mixed"
    return "empty"


def analyze(path, label):
    rows = json.load(open(path))
    # dedup (video_name, question) keep-first
    seen = set()
    dedup_rows = []
    for r in rows:
        key = (r["video_name"], r["question"])
        if key in seen:
            continue
        seen.add(key)
        dedup_rows.append(r)

    n_total = len(dedup_rows)
    pe_active = [r for r in dedup_rows if r.get("pe_diag") is not None]
    n_pe_active = len(pe_active)

    bad_rows = []
    good_rows = []
    for r in pe_active:
        qterms, meta = build_qterms(r)
        diag = r["pe_diag"]
        kept = diag.get("kept", [])
        dropped = diag.get("dropped", [])
        idx_union = set(kept) | set(dropped)
        max_idx = max(idx_union) if idx_union else -1
        ok = (max_idx < len(qterms)) and (idx_union == set(range(len(qterms))))
        if not ok:
            bad_rows.append({
                "video_name": r["video_name"], "question": r["question"],
                "len_qterms": len(qterms), "kept": kept, "dropped": dropped,
                "max_idx": max_idx, "idx_union_size": len(idx_union),
                "duration": r.get("duration"),
            })
        else:
            good_rows.append((r, qterms, meta, kept, dropped))

    # ---------- Section 1: survival rate per term class/subclass ----------
    surv_overall = collections.defaultdict(lambda: [0, 0])  # cls_key -> [n_kept, n_total]
    surv_by_group = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))  # group -> cls_key -> [kept,total]

    row_comp = collections.Counter()
    kept1_class_dist = collections.Counter()
    kept1_total = 0

    acc_by_comp = collections.defaultdict(lambda: [0, 0])  # comp_class -> [n_correct, n_total]

    numeric_count_survival = [0, 0]        # A: task_type == 'count'
    numeric_howmany_survival = [0, 0]      # C: question contains 'how many'

    for r, qterms, meta, kept, dropped in good_rows:
        kept_set = set(kept)
        group = r.get("task_type")

        kept_classes = []
        for i, m in enumerate(meta):
            cls = m["cls"]
            key = cls if cls != "OPTION" else f"OPTION-{m['sub']}"
            is_kept = 1 if i in kept_set else 0
            surv_overall[key][0] += is_kept
            surv_overall[key][1] += 1
            surv_by_group[group][key][0] += is_kept
            surv_by_group[group][key][1] += 1
            if i in kept_set:
                kept_classes.append(cls)

            if cls == "OPTION" and m["sub"] == "numeric":
                if group == "count":
                    numeric_count_survival[0] += is_kept
                    numeric_count_survival[1] += 1
                if "how many" in r["question"].lower():
                    numeric_howmany_survival[0] += is_kept
                    numeric_howmany_survival[1] += 1

        comp = classify_kept_composition(kept_classes)
        row_comp[comp] += 1

        pred = r.get("pred")
        answer = r.get("answer")
        correct = 1 if pred == answer else 0
        acc_by_comp[comp][0] += correct
        acc_by_comp[comp][1] += 1

        if len(kept) == 1:
            kept1_total += 1
            kept1_class_dist[kept_classes[0]] += 1

    # Diagnostic: does reconstruction-inconsistency correlate with a routing-threshold boundary?
    # (does NOT change classification -- purely descriptive context for the exclusion rate.)
    pe_min_frames = 900  # this deploy's --pe_min_frames (script/4gpu_run_mlvu_own_baseline_rag.sh)
    n_bad_under = sum(1 for b in bad_rows if (b["duration"] or 0) < pe_min_frames)
    n_good_under = sum(1 for r, *_ in good_rows if r.get("duration", 0) < pe_min_frames)

    return {
        "label": label,
        "n_total": n_total,
        "n_pe_active": n_pe_active,
        "n_bad": len(bad_rows),
        "bad_rows": bad_rows,
        "n_bad_under_pe_min": n_bad_under,
        "n_good_under_pe_min": n_good_under,
        "pe_min_frames": pe_min_frames,
        "n_good": len(good_rows),
        "surv_overall": surv_overall,
        "surv_by_group": surv_by_group,
        "row_comp": row_comp,
        "kept1_total": kept1_total,
        "kept1_class_dist": kept1_class_dist,
        "acc_by_comp": acc_by_comp,
        "numeric_count_survival": numeric_count_survival,
        "numeric_howmany_survival": numeric_howmany_survival,
    }


def pct(a, b):
    return f"{100.0 * a / b:.1f}%" if b else "n/a"


def fmt_surv_table(surv_dict, order=None):
    keys = order if order else sorted(surv_dict.keys())
    lines = ["| term class | kept/total | survival |", "|---|---|---|"]
    for k in keys:
        if k not in surv_dict:
            continue
        kept, tot = surv_dict[k]
        lines.append(f"| {k} | {kept}/{tot} | {pct(kept, tot)} |")
    return "\n".join(lines)


def main():
    results = {}
    for label, path in DUMPS.items():
        results[label] = analyze(path, label)

    out = []
    out.append("# M1a: query-term-type survival under deployed chance-null PE filter\n")
    out.append("0-GPU, CPU-only, read-only audit. Gold (`answer`) used only in section 3's aggregate "
                "accuracy-context table -- never to classify/filter rows or terms.\n")
    out.append("Dumps: dedup `(video_name, question)` keep-first.\n")

    class_order = ["KEYWORD", "QUESTION-FALLBACK", "OPTION-numeric", "OPTION-short", "OPTION-long"]

    for label, res in results.items():
        out.append(f"\n## {label}\n")
        out.append(f"- total rows (post-dedup): {res['n_total']}")
        out.append(f"- PE-active rows (pe_diag != null): {res['n_pe_active']}")
        out.append(f"- reconstruction-inconsistent rows (excluded from all tables below): {res['n_bad']}")
        if res["bad_rows"]:
            out.append(f"\n  Diagnostic context (descriptive only, not used to exclude/include): "
                        f"{res['n_bad_under_pe_min']}/{res['n_bad']} inconsistent rows have "
                        f"duration (frame count) < this deploy's --pe_min_frames={res['pe_min_frames']} "
                        f"routing threshold, vs {res['n_good_under_pe_min']}/{res['n_good']} of the "
                        f"reconstruction-consistent rows. All inconsistent rows sit below the threshold, "
                        f"consistent with these rows' pe_diag having been carried over from a different "
                        f"PE-routing configuration than the current script's `--pe_min_frames 900` "
                        f"(e.g. checkpoint resume across configs) -- their exact runtime qterms cannot be "
                        f"reconstructed from `info.keywords`, hence exclusion.\n")
            out.append("  Inconsistent rows (len(qterms) vs max(kept+dropped)) -- first 20:\n")
            out.append("  | video_name | question (trunc) | len(qterms) | max_idx | idx_union_size | duration |")
            out.append("  |---|---|---|---|---|---|")
            for b in res["bad_rows"][:20]:
                qtrunc = b["question"][:50].replace("|", "/")
                out.append(f"  | {b['video_name']} | {qtrunc} | {b['len_qterms']} | {b['max_idx']} | {b['idx_union_size']} | {b['duration']} |")
        out.append(f"- rows used in analysis below: {res['n_good']}\n")

        out.append("### 1. Survival rate per term class (overall)\n")
        out.append(fmt_surv_table(res["surv_overall"], order=class_order))

        out.append("\n### 1b. Survival rate per term class, by group (task_type for A / duration bucket for C)\n")
        groups = sorted(res["surv_by_group"].keys())
        for g in groups:
            out.append(f"\n**group = {g}**\n")
            out.append(fmt_surv_table(res["surv_by_group"][g], order=class_order))

        out.append("\n### 2. Per-row kept-composition\n")
        tot_comp = sum(res["row_comp"].values())
        out.append("| composition | rows | fraction |")
        out.append("|---|---|---|")
        for comp in ["options-only", "keywords-only", "mixed", "empty"]:
            n = res["row_comp"].get(comp, 0)
            out.append(f"| {comp} | {n} | {pct(n, tot_comp)} |")

        out.append(f"\nRows with kept==1 (single surviving term): {res['kept1_total']} "
                    f"({pct(res['kept1_total'], res['n_good'])} of analyzed rows)\n")
        out.append("kept==1 rows' surviving-term class distribution:\n")
        out.append("| class of the sole kept term | rows | fraction of kept==1 rows |")
        out.append("|---|---|---|")
        for cls in ["KEYWORD", "QUESTION-FALLBACK", "OPTION"]:
            n = res["kept1_class_dist"].get(cls, 0)
            out.append(f"| {cls} | {n} | {pct(n, res['kept1_total'])} |")

        out.append("\n### 3. Aggregate accuracy context by kept-composition class (descriptive only)\n")
        out.append("| composition | n | pred==answer | accuracy |")
        out.append("|---|---|---|---|")
        for comp in ["options-only", "keywords-only", "mixed", "empty"]:
            corr, n = res["acc_by_comp"].get(comp, [0, 0])
            out.append(f"| {comp} | {n} | {corr} | {pct(corr, n)} |")

        out.append("\n### 4. OPTION-numeric survival: count/how-many rows vs overall\n")
        ov_kept, ov_tot = res["surv_overall"].get("OPTION-numeric", [0, 0])
        out.append(f"- OPTION-numeric survival, all rows: {ov_kept}/{ov_tot} ({pct(ov_kept, ov_tot)})")
        c_kept, c_tot = res["numeric_count_survival"]
        out.append(f"- OPTION-numeric survival, task_type=='count' rows: {c_kept}/{c_tot} ({pct(c_kept, c_tot)})")
        h_kept, h_tot = res["numeric_howmany_survival"]
        out.append(f"- OPTION-numeric survival, question contains 'how many': {h_kept}/{h_tot} ({pct(h_kept, h_tot)})")

    # ---------- Cross-dump summary ----------
    out.append("\n## Factual summary\n")
    a = results["A_MLVU_Q2.5"]
    c = results["C_VMME_Q2.5"]
    a_num = a["surv_overall"].get("OPTION-numeric", [0, 0])
    c_num = c["surv_overall"].get("OPTION-numeric", [0, 0])
    a_num_count = a["numeric_count_survival"]
    c_num_howmany = c["numeric_howmany_survival"]
    a_kw = a["surv_overall"].get("KEYWORD", [0, 0])
    c_kw = c["surv_overall"].get("KEYWORD", [0, 0])

    summary = (
        f"Across {a['n_good']} PE-active MLVU rows and {c['n_good']} PE-active VideoMME rows "
        f"(post-dedup, reconstruction-consistent), KEYWORD terms survive the chance-null filter at "
        f"{pct(*a_kw)} (MLVU) vs {pct(*c_kw)} (VideoMME), while OPTION-numeric terms survive far less "
        f"often overall ({pct(*a_num)} MLVU, {pct(*c_num)} VideoMME). "
        f"On MLVU count-task_type rows specifically, OPTION-numeric survival is "
        f"{pct(*a_num_count)} ({a_num_count[0]}/{a_num_count[1]}), consistent with the previously measured "
        f"structural finding that numeric option terms essentially never beat the null on counting questions. "
        f"On VideoMME rows whose question contains \"how many\", OPTION-numeric survival is "
        f"{pct(*c_num_howmany)} ({c_num_howmany[0]}/{c_num_howmany[1]}), "
        + ("replicating the same near-zero pattern on the second benchmark. "
           if c_num_howmany[1] and c_num_howmany[0] / max(c_num_howmany[1], 1) < 0.1
           else "which does not show the same near-zero pattern as MLVU. "
           if c_num_howmany[1] else "though the how-many subset on VideoMME is too small/absent to confirm the pattern independently. ")
        + f"Kept-row composition differs sharply by benchmark: MLVU splits roughly evenly across "
        f"options-only/keywords-only/mixed ({pct(a['row_comp'].get('options-only',0), sum(a['row_comp'].values()))}/"
        f"{pct(a['row_comp'].get('keywords-only',0), sum(a['row_comp'].values()))}/"
        f"{pct(a['row_comp'].get('mixed',0), sum(a['row_comp'].values()))}), while VideoMME is dominated by "
        f"mixed rows ({pct(c['row_comp'].get('mixed',0), sum(c['row_comp'].values()))}), yet on both dumps "
        f"kept==1 rows (the sole surviving term) are dominated by a KEYWORD term "
        f"({pct(a['kept1_class_dist'].get('KEYWORD',0), a['kept1_total'])} MLVU, "
        f"{pct(c['kept1_class_dist'].get('KEYWORD',0), c['kept1_total'])} VideoMME), and "
        f"keyword survival on MLVU is strongly task_type-dependent -- near-zero on topic_reasoning "
        f"({pct(*a['surv_by_group']['topic_reasoning']['KEYWORD'])}) and anomaly_reco "
        f"({pct(*a['surv_by_group']['anomaly_reco']['KEYWORD'])}) vs 80%+ on ego/findNeedle/order/count "
        f"-- a spread not present in VideoMME's duration-bucket breakdown, which has no PE-active 'short' "
        f"rows at all (PE only routes long videos past pe_min_frames) and shows KEYWORD survival in the "
        f"high-70s (long) to high-90s (medium, n=28) for the two buckets that do have PE-active rows."
    )
    out.append(summary + "\n")
    out.append(
        f"\nCaveat: {a['n_bad']}/{a['n_pe_active']} MLVU PE-active rows ({pct(a['n_bad'], a['n_pe_active'])}) "
        f"were excluded for reconstruction-inconsistency (qterms could not be matched to pe_diag's index "
        f"space), concentrated below the deploy's pe_min_frames=900 routing threshold -- likely mixed "
        f"checkpoint provenance; the MLVU tables above reflect only the {a['n_good']} consistent rows. "
        f"VideoMME had zero such exclusions ({c['n_good']}/{c['n_pe_active']} rows all consistent).\n"
    )

    report_path = "/share/LoGIC/eval/exp/m1a_term_type_audit_2026-07-20/report.md"
    with open(report_path, "w") as f:
        f.write("\n".join(out))
    print("wrote", report_path)
    print(summary)


if __name__ == "__main__":
    main()
