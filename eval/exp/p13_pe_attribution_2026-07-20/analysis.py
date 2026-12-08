#!/usr/bin/env python3
"""
0-GPU paired analysis: attribute the PE frame-retrieval contribution on the
rows where it actually acts (PE-routed, >=900 frames), using existing deployed
dumps. Read-only on dumps. Gold used only for scoring (paired McNemar).

Arms:
  DEPLOYED : eval/exp/videomme_own_baseline_qwen25vl_2026-07-18/qwenvl25_7b/videomme/output.json
             (full stack: PE retrieval + decode + operators; pe_diag != null => PE-routed)
  UNIFORM  : eval/exp/videomme_own_baseline_only_qwen25vl_2026-07-19/qwenvl25_7b/videomme/output.json
             (pure uniform-450 frames, no PE, no decode, no operators)

Pairing key: (video_name, question), dedup keep-first on both sides (both are
already unique here; dedup logic kept defensively).

Sections:
  1. PE-routed rows (pe_diag != null): paired deployed.pred vs uniform.pred
     -> stack-on-long attribution (whole stack delta vs uniform baseline).
  2. Operator-silent PE rows (override_by null/absent, subset of 1):
     same pred-vs-pred pairing -> removes operator effects, remaining delta
     = retrieval + decode.
  3. Same operator-silent PE rows, retrieval-only isolation:
     uniform.pred vs deployed.pred_base (pre-operator, post-decode parsed
     answer) -> both single holistic answers differing only in fed frames.
     Reported overall and by task_type/duration bucket.
  4. Context / no-retrieval control: non-PE rows (short/medium, pe_diag null)
     -> deployed.pred vs uniform.pred; frame selection is uniform-450 on
     both arms, so remaining delta is decode+operator only, not retrieval.

No design proposals. Report only.
"""
import json
import math
from collections import Counter, defaultdict

DEPLOYED_PATH = "/share/LoGIC/eval/exp/videomme_own_baseline_qwen25vl_2026-07-18/qwenvl25_7b/videomme/output.json"
UNIFORM_PATH = "/share/LoGIC/eval/exp/videomme_own_baseline_only_qwen25vl_2026-07-19/qwenvl25_7b/videomme/output.json"


def load_dedup(path):
    data = json.load(open(path))
    seen = {}
    order = []
    dupes = 0
    for r in data:
        key = (r["video_name"], r["question"])
        if key in seen:
            dupes += 1
            continue
        seen[key] = r
        order.append(key)
    return seen, order, dupes, len(data)


def mcnemar_exact(b, c):
    """Exact two-sided McNemar test p-value (binomial, p=0.5) for discordant
    pairs b (arm2 right / arm1 wrong -> 'fix') and c (arm1 right / arm2 wrong
    -> 'break')."""
    n = b + c
    if n == 0:
        return float("nan")
    k = min(b, c)
    # P(X <= k) under Binomial(n, 0.5), doubled for two-sided, capped at 1.0
    cdf = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    p = min(1.0, 2 * cdf)
    return p


def paired_table(keyed_a, keyed_b, keys, pred_field_a="pred", pred_field_b="pred",
                  answer_field="answer"):
    """
    a = reference/baseline arm, b = comparison arm.
    Returns dict with counts: n, a_acc, b_acc, both_right, both_wrong,
    fix (a wrong, b right), break (a right, b wrong), net, mcnemar_p.
    """
    n = 0
    both_right = both_wrong = fix = brk = 0
    for k in keys:
        ra = keyed_a.get(k)
        rb = keyed_b.get(k)
        if ra is None or rb is None:
            continue
        gold = ra.get(answer_field)
        pa = ra.get(pred_field_a)
        pb = rb.get(pred_field_b)
        if gold is None or pa is None or pb is None:
            continue
        n += 1
        a_right = (pa == gold)
        b_right = (pb == gold)
        if a_right and b_right:
            both_right += 1
        elif (not a_right) and (not b_right):
            both_wrong += 1
        elif (not a_right) and b_right:
            fix += 1
        else:
            brk += 1
    a_acc = (both_right + brk) / n if n else float("nan")
    b_acc = (both_right + fix) / n if n else float("nan")
    return {
        "n": n,
        "a_acc": a_acc,
        "b_acc": b_acc,
        "both_right": both_right,
        "both_wrong": both_wrong,
        "fix": fix,
        "break": brk,
        "net": fix - brk,
        "mcnemar_p": mcnemar_exact(fix, brk),
    }


def fmt_table(title, t):
    lines = []
    lines.append(f"### {title}")
    lines.append(f"n={t['n']}  a_acc={t['a_acc']*100:.2f}%  b_acc={t['b_acc']*100:.2f}%  "
                 f"delta={100*(t['b_acc']-t['a_acc']):+.2f}pp")
    lines.append(f"both_right={t['both_right']}  both_wrong={t['both_wrong']}  "
                 f"fix={t['fix']}  break={t['break']}  net={t['net']:+d}  "
                 f"McNemar p={t['mcnemar_p']:.4g}")
    return "\n".join(lines)


def main():
    dep_map, dep_order, dep_dupes, dep_raw_n = load_dedup(DEPLOYED_PATH)
    uni_map, uni_order, uni_dupes, uni_raw_n = load_dedup(UNIFORM_PATH)

    common_keys = [k for k in dep_order if k in uni_map]
    report = []
    report.append("# PE frame-retrieval attribution (0-GPU paired analysis)")
    report.append("")
    report.append(f"Deployed dump: {DEPLOYED_PATH} (raw n={dep_raw_n}, dupes dropped={dep_dupes}, unique={len(dep_map)})")
    report.append(f"Uniform dump : {UNIFORM_PATH} (raw n={uni_raw_n}, dupes dropped={uni_dupes}, unique={len(uni_map)})")
    report.append(f"Paired common keys: {len(common_keys)}")
    report.append("")

    # PE-routed rows in deployed arm
    pe_keys = [k for k in common_keys if dep_map[k].get("pe_diag") is not None]
    non_pe_keys = [k for k in common_keys if dep_map[k].get("pe_diag") is None]

    op_silent_pe_keys = [k for k in pe_keys if dep_map[k].get("override_by") is None]
    op_active_pe_keys = [k for k in pe_keys if dep_map[k].get("override_by") is not None]

    report.append(f"PE-routed rows (pe_diag != null) in deployed: {len(pe_keys)}")
    tt_pe = Counter(dep_map[k]["task_type"] for k in pe_keys)
    report.append(f"  by task_type: {dict(tt_pe)}")
    report.append(f"  operator-silent (override_by null) subset: {len(op_silent_pe_keys)}")
    report.append(f"  operator-active (override_by set) subset:  {len(op_active_pe_keys)} "
                  f"(override_by values: {dict(Counter(dep_map[k]['override_by'] for k in op_active_pe_keys))})")
    report.append(f"Non-PE rows (pe_diag == null): {len(non_pe_keys)}  "
                  f"by task_type: {dict(Counter(dep_map[k]['task_type'] for k in non_pe_keys))}")
    report.append("")

    # ---- Section 1: stack-on-long attribution ----
    report.append("## 1. Stack-on-long attribution: deployed.pred vs uniform.pred, PE-routed rows")
    report.append("(Arms differ by the WHOLE stack: retrieval + decode + operators. Not retrieval-isolated.)")
    t1 = paired_table(uni_map, dep_map, pe_keys, pred_field_a="pred", pred_field_b="pred")
    report.append(fmt_table("All PE-routed rows (n=%d)" % len(pe_keys), t1))
    report.append("")
    for tt in ["long", "medium"]:
        sub = [k for k in pe_keys if dep_map[k]["task_type"] == tt]
        if not sub:
            continue
        t = paired_table(uni_map, dep_map, sub)
        report.append(fmt_table(f"PE-routed rows, task_type={tt} (n={len(sub)})", t))
    report.append("")

    # ---- Section 2: operator-silent restriction ----
    report.append("## 2. Operator-silent PE rows: deployed.pred vs uniform.pred (removes operator effects)")
    report.append("(Remaining delta = retrieval + decode, operators excluded.)")
    t2 = paired_table(uni_map, dep_map, op_silent_pe_keys)
    report.append(fmt_table(f"Operator-silent PE rows (n={len(op_silent_pe_keys)})", t2))
    if op_active_pe_keys:
        t2b = paired_table(uni_map, dep_map, op_active_pe_keys)
        report.append(fmt_table(f"[for reference] Operator-ACTIVE PE rows excluded above (n={len(op_active_pe_keys)})", t2b))
    report.append("")

    # ---- Section 3: retrieval-only isolation ----
    report.append("## 3. Retrieval-only isolation: uniform.pred vs deployed.pred_base, operator-silent PE rows")
    report.append("(pred_base = deployed arm's pre-operator, post-decode parsed holistic answer;")
    report.append(" both sides are single holistic answers differing ONLY in fed frames -> retrieval-only delta.)")
    t3 = paired_table(uni_map, dep_map, op_silent_pe_keys, pred_field_a="pred", pred_field_b="pred_base")
    report.append(fmt_table(f"Operator-silent PE rows, retrieval-only (n={len(op_silent_pe_keys)})", t3))
    report.append("")
    report.append("By task_type:")
    for tt in ["long", "medium"]:
        sub = [k for k in op_silent_pe_keys if dep_map[k]["task_type"] == tt]
        if not sub:
            continue
        t = paired_table(uni_map, dep_map, sub, pred_field_a="pred", pred_field_b="pred_base")
        report.append(fmt_table(f"  task_type={tt} (n={len(sub)})", t))
    report.append("")
    report.append("By duration decile (operator-silent PE rows, all task_type=long/medium mixed):")
    durs = sorted(dep_map[k]["duration"] for k in op_silent_pe_keys)
    if durs:
        n_bins = 5
        bin_edges = [durs[int(i * len(durs) / n_bins)] for i in range(n_bins)] + [durs[-1] + 1]
        for i in range(n_bins):
            lo, hi = bin_edges[i], bin_edges[i + 1]
            sub = [k for k in op_silent_pe_keys if lo <= dep_map[k]["duration"] < hi]
            if not sub:
                continue
            t = paired_table(uni_map, dep_map, sub, pred_field_a="pred", pred_field_b="pred_base")
            report.append(fmt_table(f"  duration in [{lo}, {hi}) s (n={len(sub)})", t))
    report.append("")

    # ---- Section 4: no-retrieval control ----
    report.append("## 4. Context / no-retrieval control: non-PE rows (short/medium), deployed.pred vs uniform.pred")
    report.append("(Frame selection is uniform-450 on BOTH arms here; remaining delta is decode+operators only, not retrieval.)")
    t4 = paired_table(uni_map, dep_map, non_pe_keys)
    report.append(fmt_table(f"All non-PE rows (n={len(non_pe_keys)})", t4))
    for tt in ["short", "medium"]:
        sub = [k for k in non_pe_keys if dep_map[k]["task_type"] == tt]
        if not sub:
            continue
        t = paired_table(uni_map, dep_map, sub)
        report.append(fmt_table(f"Non-PE rows, task_type={tt} (n={len(sub)})", t))
    report.append("")

    text = "\n".join(report)
    print(text)
    with open("/share/LoGIC/eval/exp/p13_pe_attribution_2026-07-20/report.md", "w") as f:
        f.write(text + "\n")

    return {
        "t1": t1, "t2": t2, "t3": t3, "t4": t4,
        "pe_keys": pe_keys, "op_silent_pe_keys": op_silent_pe_keys,
        "non_pe_keys": non_pe_keys,
    }


if __name__ == "__main__":
    main()
