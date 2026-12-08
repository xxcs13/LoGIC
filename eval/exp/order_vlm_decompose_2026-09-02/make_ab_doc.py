"""Build the durable record of the split-decomposition A/B across three hosts and three benchmarks.

Only rows carrying ordering intent can differ between the two decomposition sources, because both sit
behind the same intent gate. Full-benchmark accuracy for the new arm is therefore the deployed dump's
score with those rows replaced by the new arm's answers, which isolates the decomposition change from
re-run variation on rows neither arm touches.
"""
import json
import os
import sys
from math import comb

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from utils.event_order.decompose import parse_order, is_ordering_question

HERE = os.path.dirname(os.path.abspath(__file__))
AB = os.path.join(HERE, "ab")
OUT = "/share/mosaic/data/docs/order_vlm_decompose_ab.md"
MODELS = [("Qwen2.5-VL", "qwenvl25_7b"), ("Qwen2-VL", "qwenvl2_7b"), ("LLaVA-Video", "llava_video")]
POOL = {"MLVU": 2174, "VideoMME": 2700, "LVB": 1337}

REF = {  # deployed regex-parser dumps, the generation the paper reports
    ("MLVU", "qwenvl25_7b"): "eval/exp/final_mlvu_q25_2026-07-30/qwenvl25_7b/mlvu/output.json",
    ("MLVU", "qwenvl2_7b"): "eval/exp/final_mlvu_q2vl_2026-07-30/qwenvl2_7b/mlvu/output.json",
    ("MLVU", "llava_video"): "eval/exp/lv_full_mlvu_2026-08-07/llava_video/mlvu/output.json",
    ("VideoMME", "qwenvl25_7b"): "eval/exp/final_videomme_q25_2026-07-30/qwenvl25_7b/videomme/output.json",
    ("VideoMME", "qwenvl2_7b"): "eval/exp/final_videomme_q2vl_2026-07-30/qwenvl2_7b/videomme/output.json",
    ("VideoMME", "llava_video"): "eval/exp/lv_full_videomme_2026-08-07/llava_video/videomme/output.json",
    ("LVB", "qwenvl25_7b"): "eval/exp/final_lvb_q25_2026-07-30/qwenvl25_7b/lvb/output.json",
    ("LVB", "qwenvl2_7b"): "eval/exp/final_lvb_q2vl_2026-07-30/qwenvl2_7b/lvb/output.json",
    ("LVB", "llava_video"): "eval/exp/lv_full_lvb_2026-08-07/llava_video/lvb/output.json",
}
NEW = {  # the split-decomposition legs
    ("MLVU", "qwenvl25_7b"): ("b_q25_gated", "mlvu"),
    ("MLVU", "qwenvl2_7b"): ("b_q2vl_gated", "mlvu"),
    ("MLVU", "llava_video"): ("b_mlvu_lv", "mlvu"),
    ("VideoMME", "qwenvl25_7b"): ("b_vmme_q25", "videomme"),
    ("VideoMME", "qwenvl2_7b"): ("b_vmme_q2vl", "videomme"),
    ("VideoMME", "llava_video"): ("b_vmme_lv", "videomme"),
    ("LVB", "qwenvl25_7b"): ("b_lvb_q25", "lvb"),
    ("LVB", "qwenvl2_7b"): ("b_lvb_q2vl", "lvb"),
    ("LVB", "llava_video"): ("b_lvb_lv", "lvb"),
}
PAIRED = {("MLVU", "qwenvl25_7b"): "a_q25", ("MLVU", "qwenvl2_7b"): "a_q2vl"}


def key(r):
    return (r.get("video_name"), r["question"])


def load_ref(bench, model):
    return {key(r): r for r in json.load(open(os.path.join("/share/mosaic", REF[(bench, model)])))}


def load_leg(tag, model, task):
    p = os.path.join(AB, tag, model, task, "output.json")
    if not os.path.exists(p):
        return None
    return {key(r): r for r in json.load(open(p))}


def ordering_keys(ref):
    return {k for k, r in ref.items() if is_ordering_question(r["question"])}


def supported_keys(ref):
    return {k for k in ordering_keys(ref)
            if parse_order(ref[k]["question"], ref[k]["candidates"])[1]}


def mcnemar(a_ok, b_ok):
    b = sum(1 for x, y in zip(a_ok, b_ok) if x and not y)
    c = sum(1 for x, y in zip(a_ok, b_ok) if y and not x)
    n = b + c
    if n == 0:
        return b, c, 1.0
    return b, c, min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def main():
    rows = {}
    for bench in ("MLVU", "VideoMME", "LVB"):
        for label, model in MODELS:
            ref = load_ref(bench, model)
            tag, task = NEW[(bench, model)]
            new = load_leg(tag, model, task)
            ok = {"bench": bench, "label": label, "model": model, "leg": tag,
                  "ref": ref, "new": new}
            if new is not None:
                oks = ordering_keys(ref) & set(new)
                ok["scope"] = oks
                ok["sup"] = supported_keys(ref) & set(new)
            rows[(bench, label)] = ok

    L = []
    add = L.append
    add("# Split decomposition for ordering — deployment A/B across three hosts and three benchmarks\n")
    add("The ordering operator's event list is taken from a text-only host-VLM forward and each option is "
        "resolved into a permutation in code (`--order_vlm_decompose`), replacing the regex parser that read "
        "the events out of the question with notation-specific patterns. Everything downstream — localise, "
        "sort, match, gate — is unchanged, and both sources sit behind the same ordering-intent test.\n")
    add("Only ordering-intent rows can differ, so each cell's full-benchmark accuracy is the deployed "
        "dump's score with exactly those rows replaced by the new arm's answers. This isolates the "
        "decomposition change from re-run variation on rows neither arm touches.\n")

    add("## Overall accuracy, full benchmark\n")
    add("| benchmark | pool | host | regex parser (deployed) | split decomposition | change |")
    add("|---|---|---|---|---|---|")
    for bench in ("MLVU", "VideoMME", "LVB"):
        n = POOL[bench]
        for label, model in MODELS:
            e = rows[(bench, label)]
            ref = e["ref"]
            base = sum(1 for r in ref.values() if r["pred"] == r["answer"])
            if e["new"] is None:
                add(f"| {bench} | {n} | {label} | {base}/{n} = {100*base/n:.2f} | leg missing | — |")
                continue
            scope = e["scope"]
            newc = base - sum(1 for k in scope if ref[k]["pred"] == ref[k]["answer"]) \
                        + sum(1 for k in scope if e["new"][k]["pred"] == e["new"][k]["answer"])
            add(f"| {bench} | {n} | {label} | {base}/{n} = {100*base/n:.2f} "
                f"| {newc}/{n} = {100*newc/n:.2f} | {100*(newc-base)/n:+.2f} pp ({newc-base:+d} rows) |")
    add("")

    add("## Ordering subset, supported scope\n")
    add("Semantic is the answer before the operator, temporal the answer after it.\n")
    add("| benchmark | n | host | regex: semantic → temporal | split: semantic → temporal | change |")
    add("|---|---|---|---|---|---|")
    for bench in ("MLVU", "VideoMME", "LVB"):
        for label, model in MODELS:
            e = rows[(bench, label)]
            if e["new"] is None:
                continue
            ref, new, sup = e["ref"], e["new"], e["sup"]
            rh = sum(1 for k in sup if ref[k].get("pred_holistic") == ref[k]["answer"])
            rp = sum(1 for k in sup if ref[k]["pred"] == ref[k]["answer"])
            nh = sum(1 for k in sup if new[k].get("pred_holistic") == new[k]["answer"])
            np_ = sum(1 for k in sup if new[k]["pred"] == new[k]["answer"])
            add(f"| {bench} | {len(sup)} | {label} | {rh} → {rp} ({100*rp/len(sup):.1f}) "
                f"| {nh} → {np_} ({100*np_/len(sup):.1f}) | {np_-rp:+d} rows |")
    add("")

    add("## Against the adoption bar\n")
    add("The bar allows no cell to regress by more than 0.1 pp of its full benchmark. One ordering row is "
        "worth 0.046 pp on MLVU, 0.037 pp on VideoMME and 0.075 pp on LVB, so the bar is between one and "
        "three rows depending on the cell.\n")
    add("| benchmark | host | change | verdict |")
    add("|---|---|---|---|")
    total = 0
    for bench in ("MLVU", "VideoMME", "LVB"):
        n = POOL[bench]
        for label, model in MODELS:
            e = rows[(bench, label)]
            if e["new"] is None:
                add(f"| {bench} | {label} | leg missing | — |")
                continue
            ref, scope = e["ref"], e["scope"]
            d = (sum(1 for k in scope if e["new"][k]["pred"] == e["new"][k]["answer"])
                 - sum(1 for k in scope if ref[k]["pred"] == ref[k]["answer"]))
            total += d
            pp = 100 * d / n
            add(f"| {bench} | {label} | {pp:+.2f} pp ({d:+d} rows) "
                f"| {'within' if pp >= -0.1 else '**exceeds**'} |")
    add(f"\nSum over the nine cells: **{total:+d} rows**.\n")

    if PAIRED:
        add("## Same-batch paired comparison\n")
        add("Two cells were run with the regex arm alongside the new arm in the same batch, which is the "
            "only comparison free of between-run variation.\n")
        add("| benchmark | host | regex arm | split arm | change | McNemar |")
        add("|---|---|---|---|---|---|")
        for (bench, model), atag in PAIRED.items():
            label = next(l for l, m in MODELS if m == model)
            e = rows[(bench, label)]
            a = load_leg(atag, model, NEW[(bench, model)][1])
            if a is None or e["new"] is None:
                continue
            ks = sorted(set(a) & set(e["new"]))
            aok = [a[k]["pred"] == a[k]["answer"] for k in ks]
            bok = [e["new"][k]["pred"] == e["new"][k]["answer"] for k in ks]
            x, y, p = mcnemar(aok, bok)
            add(f"| {bench} | {label} | {sum(aok)}/{len(ks)} | {sum(bok)}/{len(ks)} "
                f"| {sum(bok)-sum(aok):+d} rows | A>B {x}, B>A {y}, p = {p:.3f} |")
        add("")

    add("## What the change costs and what it removes\n")
    add("| | regex parser | split decomposition |")
    add("|---|---|---|")
    add("| event text | cut from the question by notation-specific patterns | read out by the host VLM |")
    add("| notations handled | five branches pairing stem and option conventions | one rule, options only |")
    add("| option orderings | read by the same branch that read the events | resolved in code, by name or "
        "by ordinal reference |")
    add("| decompose forwards | none | one per ordering-intent row (259 of 2174 on MLVU) |")
    add("| determinism | exact | greedy, so stable per host, but the decomposition differs between hosts |")
    add("| residual assumption | stem and option notation taxonomy | an option's ordinal references index "
        "into the event list |")
    add("")

    add("## Provenance\n")
    add("| benchmark | host | regex reference | split-decomposition leg |")
    add("|---|---|---|---|")
    for bench in ("MLVU", "VideoMME", "LVB"):
        for label, model in MODELS:
            add(f"| {bench} | {label} | `{REF[(bench, model)]}` | "
                f"`eval/exp/order_vlm_decompose_2026-09-02/ab/{NEW[(bench, model)][0]}` |")
    add("\nThe MLVU legs cover the `order` category, the other two the videos carrying an ordering-intent "
        "question; rows outside the intent gate are byte-identical between arms and are taken from the "
        "reference dump.\n")

    body = "\n".join(L) + "\n"
    with open(OUT, "w") as f:
        f.write(body)
    print(body)
    print(f"[written] {OUT}")


if __name__ == "__main__":
    main()
