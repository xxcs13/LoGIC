"""Build the durable record of the VideoMME no-subtitle ablation ladder.

Four cumulative configurations per host, matching the subtitled ladder the deployed table reports: the
frozen host alone, plus chance-referenced retrieval, plus prior-contrastive decoding, plus the
structural operators. The subtitled column is transcribed from the paper table for reference and is
labelled as such; every no-subtitle figure is read from a dump named at the end.
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = "/share/mosaic/data/docs/videomme_nosub_ladder.md"
N = 2700

HOSTS = [("Qwen2-VL-7B", "qwenvl2_7b"), ("Qwen2.5-VL-7B", "qwenvl25_7b"), ("LLaVA-Video-7B", "llava_video")]
RUNGS = [("w/o LoGIC", "uniform"),
         ("+ evidence retrieval", "ret"),
         ("+ prior contrast", "retdec"),
         ("+ grounded temporal execution", "full")]

# The deployed rung already existed for each host; the other three come from this ladder.
FULL = {"qwenvl25_7b": "eval/exp/lad_videomme_full_nosub_q25_2026-07-31",
        "qwenvl2_7b": "eval/exp/lad_videomme_full_nosub_q2vl_2026-07-31",
        "llava_video": "eval/exp/lv_full_videomme_nosub_2026-08-10"}

# Subtitled figures as printed in the paper's cumulative table, for side-by-side reference only.
WITH_SUB = {"qwenvl2_7b": [69.9, 70.3, 70.7, 71.0],
            "qwenvl25_7b": [71.9, 72.5, 74.4, 74.4],
            "llava_video": [70.0, 70.6, 71.1, 71.5]}

FLAGS = {"uniform": "`--no_subtitle`",
         "ret": "`--enable_pe_retrieve --pe_frame_null --no_subtitle`",
         "retdec": "`--enable_pe_retrieve --pe_frame_null --enable_decode --no_subtitle`",
         "full": "`--mosaic --no_subtitle`"}


def dump_path(model, rung):
    root = FULL[model] if rung == "full" else os.path.join(HERE, f"{rung}_{model}")
    hits = glob.glob(os.path.join("/share/mosaic", root, "**", "videomme", "output.json"),
                     recursive=True) if rung == "full" else \
        glob.glob(os.path.join(root, "**", "videomme", "output.json"), recursive=True)
    return hits[0] if hits else None


def score(path):
    d = json.load(open(path))
    out = {"n": len(d), "correct": sum(1 for r in d if r["pred"] == r["answer"])}
    for b in ("short", "medium", "long"):
        rs = [r for r in d if r.get("task_type") == b]
        out[b] = (sum(1 for r in rs if r["pred"] == r["answer"]), len(rs)) if rs else None
    return out


def main():
    cells = {}
    for _, model in HOSTS:
        for _, rung in RUNGS:
            p = dump_path(model, rung)
            cells[(model, rung)] = (score(p), p) if p else (None, None)

    L = []
    add = L.append
    add("# VideoMME without subtitles — cumulative ablation ladder\n")
    add("The same four cumulative configurations the subtitled table reports, run with `--no_subtitle` "
        "so the host answers from frames alone. Accuracy is over the full 2700-question pool.\n")

    add("## Accuracy (%)\n")
    add("| Configuration | " + " | ".join(h for h, _ in HOSTS) + " |")
    add("|---|" + "---|" * len(HOSTS))
    for label, rung in RUNGS:
        row = []
        for _, model in HOSTS:
            s, _p = cells[(model, rung)]
            row.append(f"{100*s['correct']/s['n']:.1f}" if s else "missing")
        add(f"| {label} | " + " | ".join(row) + " |")
    gains = []
    for _, model in HOSTS:
        u, f = cells[(model, "uniform")][0], cells[(model, "full")][0]
        gains.append(f"+{100*(f['correct']-u['correct'])/N:.1f}" if u and f else "—")
    add("| *matched endpoint gain* | " + " | ".join(f"*{g}*" for g in gains) + " |")
    add("")

    add("## Beside the subtitled figures\n")
    add("Subtitled values are as printed in the paper's cumulative table; no-subtitle values are measured "
        "here. The gap is what the subtitle track is worth at each rung.\n")
    add("| Configuration | " + " | ".join(f"{h} w/ sub | {h} w/o sub | Δ" for h, _ in HOSTS) + " |")
    add("|---|" + "---|" * (3 * len(HOSTS)))
    for i, (label, rung) in enumerate(RUNGS):
        row = []
        for _, model in HOSTS:
            s, _p = cells[(model, rung)]
            ws = WITH_SUB[model][i]
            if s:
                nos = 100 * s["correct"] / s["n"]
                row += [f"{ws:.1f}", f"{nos:.1f}", f"{nos-ws:+.1f}"]
            else:
                row += [f"{ws:.1f}", "missing", "—"]
        add(f"| {label} | " + " | ".join(row) + " |")
    add("")

    add("## By video duration, without subtitles\n")
    add("Subtitles carry most of their value on the long split, so the no-subtitle ladder is reported "
        "per duration as well.\n")
    add("| host | configuration | short | medium | long | overall |")
    add("|---|---|---|---|---|---|")
    for host, model in HOSTS:
        for label, rung in RUNGS:
            s, _p = cells[(model, rung)]
            if not s:
                add(f"| {host} | {label} | missing | | | |")
                continue
            def pct(k):
                return f"{100*s[k][0]/s[k][1]:.1f}" if s[k] else "n/a"
            add(f"| {host} | {label} | {pct('short')} | {pct('medium')} | {pct('long')} "
                f"| {100*s['correct']/s['n']:.1f} |")
    add("")

    add("## Configurations\n")
    add("| rung | flags |")
    add("|---|---|")
    for label, rung in RUNGS:
        add(f"| {label} | {FLAGS[rung]} |")
    add("\nVideoMME carries the per-frame chance test (`--pe_frame_null`) in every retrieval rung, and "
        "`--mosaic` on this benchmark expands to retrieval with that test, prior-contrastive decoding and "
        "the ordering operator; the recurrence operator stays off on VideoMME.\n")

    add("## Dumps\n")
    add("| host | configuration | correct / n | dump |")
    add("|---|---|---|---|")
    for host, model in HOSTS:
        for label, rung in RUNGS:
            s, p = cells[(model, rung)]
            rel = os.path.relpath(p, "/share/mosaic") if p else "—"
            add(f"| {host} | {label} | {s['correct']}/{s['n']} | `{rel}` |" if s
                else f"| {host} | {label} | missing | — |")
    add("")

    body = "\n".join(L) + "\n"
    with open(OUT, "w") as f:
        f.write(body)
    print(body)
    print(f"[written] {OUT}")


if __name__ == "__main__":
    main()
