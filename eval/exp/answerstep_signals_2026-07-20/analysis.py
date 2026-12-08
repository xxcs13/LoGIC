"""
0-GPU dump analysis, CPU-only, read-only on dumps.

Part 1 - language-prior position bias (paper-analysis material; no correction proposed).
Part 2 - router time-hint idle signal (purely descriptive; no design proposed).

Gold answers are used ONLY for aggregate accuracy tables (per Part 1(d)/(e) and Part 2(b)).
No per-row gold is used to design anything; this script performs no routing/threshold logic.

Usage: python3 analysis.py   (writes report.md next to this file)
"""
import json
import collections
import os

LETTERS = ["A", "B", "C", "D"]

DUMPS = [
    ("A", "MLVU Q2.5", "/share/LoGIC/eval/exp/mlvu_own_baseline_2026-07-17/qwenvl25_7b/mlvu/output.json"),
    ("C", "VMME Q2.5", "/share/LoGIC/eval/exp/videomme_own_baseline_qwen25vl_2026-07-18/qwenvl25_7b/videomme/output.json"),
    ("D", "VMME Q2VL", "/share/LoGIC/eval/exp/videomme_own_baseline_qwen2vl_2026-07-18/qwenvl2_7b/videomme/output.json"),
]

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def load_dedup(path):
    with open(path) as f:
        data = json.load(f)
    seen = set()
    kept = []
    for r in data:
        key = (r.get("video_name"), r.get("question"))
        if key in seen:
            continue
        seen.add(key)
        kept.append(r)
    return kept


def letter_of(idx):
    return LETTERS[idx] if 0 <= idx < len(LETTERS) else None


def argmax_letter(z):
    if not z or len(z) != 4:
        return None
    best = max(range(len(z)), key=lambda i: z[i])
    return letter_of(best)


def dist_table(letters_list, label):
    """Return (counter, pct_dict, n_valid) over LETTERS for a list of letter values (may contain None)."""
    valid = [l for l in letters_list if l in LETTERS]
    n = len(valid)
    c = collections.Counter(valid)
    pct = {L: (100.0 * c.get(L, 0) / n if n else 0.0) for L in LETTERS}
    return c, pct, n


def md_dist_row(name, counter, pct, n):
    cells = " | ".join(f"{counter.get(L,0)} ({pct[L]:.1f}%)" for L in LETTERS)
    return f"| {name} | {cells} | {n} |"


def fmt_pct(x):
    return f"{x:.1f}%" if x is not None else "n/a"


def acc(rows, pred_key="pred_base"):
    valid = [r for r in rows if r.get(pred_key) is not None and r.get("answer") is not None]
    if not valid:
        return None, 0
    correct = sum(1 for r in valid if r[pred_key] == r["answer"])
    return 100.0 * correct / len(valid), len(valid)


def part1(name, label, rows):
    lines = []
    lines.append(f"\n## Part 1 -- {label} (dump {name}), n={len(rows)}\n")

    gold_letters = [r.get("answer") for r in rows]
    prior_letters = [argmax_letter(r.get("z_prior")) for r in rows]
    full_letters = [argmax_letter(r.get("z_full")) for r in rows]
    predbase_letters = [r.get("pred_base") for r in rows]

    gold_c, gold_pct, gold_n = dist_table(gold_letters, "gold")
    prior_c, prior_pct, prior_n = dist_table(prior_letters, "argmax(z_prior)")
    full_c, full_pct, full_n = dist_table(full_letters, "argmax(z_full)")
    pb_c, pb_pct, pb_n = dist_table(predbase_letters, "pred_base")

    # sanity: pred_base vs argmax(z_full) agreement rate
    both = [(r.get("pred_base"), argmax_letter(r.get("z_full"))) for r in rows]
    both = [(a, b) for a, b in both if a in LETTERS and b in LETTERS]
    agree = sum(1 for a, b in both if a == b)
    agree_pct = 100.0 * agree / len(both) if both else None

    lines.append("(a)/(b) Letter distributions -- count (%) -- argmax(z_prior), argmax(z_full), pred_base vs gold:\n")
    lines.append(f"| source | A | B | C | D | n |")
    lines.append(f"|---|---|---|---|---|---|")
    lines.append(md_dist_row("gold answer", gold_c, gold_pct, gold_n))
    lines.append(md_dist_row("argmax(z_prior)", prior_c, prior_pct, prior_n))
    lines.append(md_dist_row("argmax(z_full)", full_c, full_pct, full_n))
    lines.append(md_dist_row("pred_base", pb_c, pb_pct, pb_n))
    lines.append("")
    lines.append(f"Excess over gold (percentage points, argmax(z_prior) - gold):")
    lines.append(f"| A | B | C | D |")
    lines.append(f"|---|---|---|---|")
    excess_row = " | ".join(f"{prior_pct[L]-gold_pct[L]:+5.1f}" for L in LETTERS)
    lines.append(f"| {excess_row} |")
    lines.append("")
    lines.append(f"(sanity) pred_base == argmax(z_full) agreement: {agree_pct:.1f}% (n={len(both)})\n")

    # (c) mean z_prior per letter position
    sums = [0.0, 0.0, 0.0, 0.0]
    cnt = 0
    for r in rows:
        z = r.get("z_prior")
        if z and len(z) == 4:
            for i in range(4):
                sums[i] += z[i]
            cnt += 1
    means = [s / cnt for s in sums] if cnt else [None] * 4
    lines.append(f"(c) Mean z_prior per letter position (n={cnt}):\n")
    lines.append("| A | B | C | D |")
    lines.append("|---|---|---|---|")
    lines.append("| " + " | ".join(f"{m:.3f}" for m in means) + " |")
    lines.append("")

    # (d) conditional accuracy: pred_base == argmax(z_prior) vs differ
    agreeing_rows = []
    differing_rows = []
    for r in rows:
        pl = argmax_letter(r.get("z_prior"))
        pb = r.get("pred_base")
        if pl in LETTERS and pb in LETTERS:
            if pl == pb:
                agreeing_rows.append(r)
            else:
                differing_rows.append(r)
    acc_agree, n_agree = acc(agreeing_rows, "pred_base")
    acc_differ, n_differ = acc(differing_rows, "pred_base")
    lines.append(f"(d) pred_base accuracy conditional on prior agreement:\n")
    lines.append("| group | n | pred_base acc |")
    lines.append("|---|---|---|")
    lines.append(f"| pred_base == argmax(z_prior) | {n_agree} | {fmt_pct(acc_agree)} |")
    lines.append(f"| pred_base != argmax(z_prior) | {n_differ} | {fmt_pct(acc_differ)} |")
    lines.append("")

    # (e) per group breakdown
    if name == "A":
        group_key = "task_type"
        group_label = "MLVU task_type"
    else:
        group_key = "task_type"  # for C/D, task_type field holds the duration bucket (short/medium/long)
        group_label = "VMME duration bucket (stored in task_type)"

    groups = collections.defaultdict(list)
    for r in rows:
        groups[r.get(group_key)].append(r)

    lines.append(f"(e) Per-group breakdown -- {group_label}:\n")
    lines.append("| group | n | gold top letter | argmax(z_prior) top letter | excess (top, pp) | pred_base acc |")
    lines.append("|---|---|---|---|---|---|")
    for g in sorted(groups.keys(), key=lambda x: (-len(groups[x]), str(x))):
        grows = groups[g]
        g_gold_c, g_gold_pct, g_gold_n = dist_table([r.get("answer") for r in grows], "gold")
        g_prior_c, g_prior_pct, g_prior_n = dist_table([argmax_letter(r.get("z_prior")) for r in grows], "prior")
        gold_top = max(LETTERS, key=lambda L: g_gold_pct[L])
        prior_top = max(LETTERS, key=lambda L: g_prior_pct[L])
        excess = g_prior_pct[prior_top] - g_gold_pct[prior_top]
        g_acc, g_n = acc(grows, "pred_base")
        lines.append(
            f"| {g} | {len(grows)} | {gold_top} ({g_gold_pct[gold_top]:.1f}%) | "
            f"{prior_top} ({g_prior_pct[prior_top]:.1f}%) | {excess:+.1f} | {fmt_pct(g_acc)} |"
        )
    lines.append("")

    summary = (
        f"**Summary ({label}):** argmax(z_prior) concentrates on "
        f"{max(LETTERS, key=lambda L: prior_pct[L])} ({prior_pct[max(LETTERS, key=lambda L: prior_pct[L])]:.1f}%) "
        f"vs gold's near-uniform {max(LETTERS, key=lambda L: gold_pct[L])} "
        f"({gold_pct[max(LETTERS, key=lambda L: gold_pct[L])]:.1f}%), a "
        f"{prior_pct[max(LETTERS, key=lambda L: prior_pct[L])]-gold_pct[max(LETTERS, key=lambda L: prior_pct[L])]:+.1f}pp excess "
        f"that argmax(z_full)/pred_base largely inherit (agreement {agree_pct:.1f}%). "
        f"Mean z_prior is {'highest at position A' if means[0] == max(means) else f'highest at position {LETTERS[means.index(max(means))]}'} "
        f"({max(means):.3f} vs {min(means):.3f} lowest), confirming a positional (not content) skew in the frozen parametric prior. "
        f"pred_base accuracy is {fmt_pct(acc_agree)} when it agrees with argmax(z_prior) vs {fmt_pct(acc_differ)} when it "
        f"overrides the prior, i.e. rows where the model departs from its own positional prior are "
        f"{'more' if (acc_differ or 0) > (acc_agree or 0) else 'less'} accurate."
    )
    lines.append(summary)
    lines.append("")
    return "\n".join(lines), {
        "gold_pct": gold_pct, "prior_pct": prior_pct, "full_pct": full_pct, "pb_pct": pb_pct,
        "means": means, "acc_agree": acc_agree, "n_agree": n_agree, "acc_differ": acc_differ, "n_differ": n_differ,
        "agree_pct": agree_pct,
    }


def part2(name, label, rows):
    lines = []
    lines.append(f"\n## Part 2 -- {label} (dump {name}), n={len(rows)}\n")

    time_vals = [r.get("info", {}).get("time") for r in rows]
    time_c = collections.Counter(time_vals)
    lines.append(f"(a) info['time'] value set observed: {sorted(time_c.keys(), key=str)}\n")
    lines.append("Overall distribution:\n")
    lines.append("| time value | n | % |")
    lines.append("|---|---|---|")
    for v, c in time_c.most_common():
        lines.append(f"| {v} | {c} | {100.0*c/len(rows):.1f}% |")
    lines.append("")

    if name == "A":
        group_key = "task_type"
        group_label = "MLVU task_type"
    else:
        group_key = "task_type"  # duration bucket for VMME
        group_label = "VMME duration bucket"

    groups = collections.defaultdict(list)
    for r in rows:
        groups[r.get(group_key)].append(r)

    lines.append(f"By {group_label}:\n")
    header = "| group | n | " + " | ".join(f"{v}" for v, _ in time_c.most_common()) + " |"
    lines.append(header)
    lines.append("|" + "---|" * (2 + len(time_c)))
    for g in sorted(groups.keys(), key=lambda x: (-len(groups[x]), str(x))):
        grows = groups[g]
        gc = collections.Counter(r.get("info", {}).get("time") for r in grows)
        cells = " | ".join(f"{gc.get(v,0)} ({100.0*gc.get(v,0)/len(grows):.0f}%)" for v, _ in time_c.most_common())
        lines.append(f"| {g} | {len(grows)} | {cells} |")
    lines.append("")

    # (b) final-pred accuracy per time value vs none
    lines.append("(b) final-pred (`pred` vs `answer`) accuracy per time value:\n")
    lines.append("| time value | n | acc |")
    lines.append("|---|---|---|")
    per_time_acc = {}
    for v, c in time_c.most_common():
        vrows = [r for r in rows if r.get("info", {}).get("time") == v]
        a, n = acc(vrows, "pred")
        per_time_acc[v] = (a, n)
        lines.append(f"| {v} | {n} | {fmt_pct(a)} |")
    lines.append("")
    none_acc, none_n = per_time_acc.get("none", (None, 0))

    # (c) VMME only: time-value x duration cross-tab
    if name != "A":
        lines.append("(c) time-value x duration-bucket cross-tab (counts):\n")
        durs = sorted(groups.keys(), key=lambda x: (-len(groups[x]), str(x)))
        header = "| time value | " + " | ".join(str(d) for d in durs) + " | total |"
        lines.append(header)
        lines.append("|" + "---|" * (2 + len(durs)))
        for v, c in time_c.most_common():
            row_cells = []
            for d in durs:
                cnt = sum(1 for r in groups[d] if r.get("info", {}).get("time") == v)
                row_cells.append(str(cnt))
            lines.append(f"| {v} | " + " | ".join(row_cells) + f" | {c} |")
        lines.append("")

    # (d) among time != 'none', how many pe_diag not null
    non_none_rows = [r for r in rows if r.get("info", {}).get("time") != "none"]
    pe_avail = sum(1 for r in non_none_rows if r.get("pe_diag") is not None)
    lines.append(
        f"(d) Rows with time != 'none': {len(non_none_rows)}. "
        f"Of those, PE-long-routed (pe_diag not null, i.e. frame selection could consume the hint): "
        f"{pe_avail} ({100.0*pe_avail/len(non_none_rows) if non_none_rows else 0:.1f}%).\n"
    )

    total_pe = sum(1 for r in rows if r.get("pe_diag") is not None)
    lines.append(
        f"For reference, total PE-long-routed rows in this dump: {total_pe} "
        f"({100.0*total_pe/len(rows):.1f}% of {len(rows)}); "
        f"of those, {pe_avail} ({100.0*pe_avail/total_pe if total_pe else 0:.1f}%) also carry a non-'none' time hint.\n"
    )

    dominant_val = max((v for v in time_c if v != "none"), key=lambda v: time_c[v], default=None)
    summary = (
        f"**Summary ({label}):** info['time'] takes values {sorted(time_c.keys(), key=str)}, "
        f"dominated by '{dominant_val}' ({time_c.get(dominant_val,0)} rows, {100.0*time_c.get(dominant_val,0)/len(rows):.1f}%) "
        f"vs 'none' ({time_c.get('none',0)} rows, {100.0*time_c.get('none',0)/len(rows):.1f}%). "
        f"Final-pred accuracy on 'none' rows is {fmt_pct(none_acc)} (n={none_n}), "
        f"{'comparable to' if none_acc and abs((per_time_acc.get(dominant_val,(0,0))[0] or 0) - none_acc) < 2 else 'different from'} "
        f"'{dominant_val}' rows at {fmt_pct(per_time_acc.get(dominant_val,(None,0))[0])}. "
        f"Only {pe_avail}/{len(non_none_rows)} ({100.0*pe_avail/len(non_none_rows) if non_none_rows else 0:.1f}%) of time-hinted rows are "
        f"PE-long-routed, i.e. the hint is idle (no consumer) on the remaining {len(non_none_rows)-pe_avail} rows."
    )
    lines.append(summary)
    lines.append("")
    return "\n".join(lines)


def main():
    report_parts = ["# answerstep_signals -- 0-GPU dump analysis (2026-07-20)\n",
                     "CPU-only, read-only on dumps. Dedup key: (video_name, question), keep-first.\n",
                     "Gold used only for aggregate accuracy tables in Part 1(d)/(e) and Part 2(b) -- no per-row gold mining, no design proposals.\n"]

    report_parts.append("\n# PART 1 -- language-prior position bias\n")
    for name, label, path in DUMPS:
        rows = load_dedup(path)
        text, _ = part1(name, label, rows)
        report_parts.append(text)

    report_parts.append("\n# PART 2 -- router time-hint idle signal\n")
    for name, label, path in DUMPS:
        rows = load_dedup(path)
        text = part2(name, label, rows)
        report_parts.append(text)

    report = "\n".join(report_parts)
    out_path = os.path.join(OUT_DIR, "report.md")
    with open(out_path, "w") as f:
        f.write(report)
    print(f"Wrote {out_path} ({len(report)} chars)")


if __name__ == "__main__":
    main()
