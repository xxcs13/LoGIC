"""Measured run-count-vs-granularity curves for the counting operator (0-GPU).

For every MLVU recurrence-count row whose video has a cached PE index, replicate
the deployed sweep (granularity g = 3 .. min(natural change-points, 60)) and
record the full counts curve, the mode, the longest-plateau value, and whether
the mode maps to the correct option.  Sanity target: deployed count accuracy is
166/206 on the full pool.
"""
import json, os, sys
from collections import Counter

os.environ.setdefault("PE_TEXT_ONLY", "1")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, "/share/mosaic")
os.chdir("/share/mosaic")

import torch
from utils.recur_count.segment import _scene_relevance_runs
from utils.recur_count.count import is_recurrence_count, event_phrase
from utils.recur_count.aggregate import numeric_options, count_to_letter
from utils.pe_rag.encoder import embed_text

DUMP = "/share/mosaic/eval/exp/mlvu_own_baseline_2026-07-17/qwenvl25_7b/mlvu/output.json"
CACHE = "/share/mosaic/graphs/pe_index/PE-Core-L14-336"
OUT = "/share/mosaic/eval/exp/gate_calibration_2026-07-22/plateau_curves.json"


def longest_plateau(counts):
    runs, i = [], 0
    while i < len(counts):
        j = i
        while j + 1 < len(counts) and counts[j + 1] == counts[i]:
            j += 1
        runs.append((counts[i], j - i + 1, i))
        i = j + 1
    return max(runs, key=lambda r: (r[1], -r[2]))


def main():
    rows = json.load(open(DUMP))
    seen = set()
    tasks = []
    for r in rows:
        k = (r["video_name"], r["question"])
        if k in seen:
            continue
        seen.add(k)
        if r.get("task_type") != "count" or not is_recurrence_count(r["question"]):
            continue
        if not numeric_options(r["candidates"]):
            continue
        stem = r["video_name"].rsplit(".", 1)[0]
        if not os.path.exists(os.path.join(CACHE, stem + ".pt")):
            continue
        tasks.append(r)
    print(f"{len(tasks)} count rows with cached index", flush=True)

    phrases = [event_phrase(r["question"]) for r in tasks]
    emb_txt = embed_text(phrases, device="cpu")

    results = []
    for i, r in enumerate(tasks):
        stem = r["video_name"].rsplit(".", 1)[0]
        d = torch.load(os.path.join(CACHE, stem + ".pt"))
        emb, idx = d["emb"].float(), d["idx"]
        E = emb / (emb.norm(dim=-1, keepdim=True) + 1e-6)
        adj = (E[:-1] * E[1:]).sum(-1)
        natural = int((adj < adj.median() - adj.std()).sum())
        gmax = max(4, min(natural, 60))
        counts = [_scene_relevance_runs(emb, idx, emb_txt[i], g) for g in range(3, gmax + 1)]
        mode = Counter(counts).most_common(1)[0][0]
        plat_val, plat_len, _ = longest_plateau(counts)
        letter = count_to_letter(mode, r["candidates"])
        results.append({"video": r["video_name"], "question": r["question"][:80],
                        "counts": counts, "natural_G": natural, "mode": mode,
                        "plateau_value": plat_val, "plateau_len": plat_len,
                        "mode_equals_plateau": mode == plat_val,
                        "pred_letter": letter, "answer": r["answer"].strip(),
                        "correct": letter == r["answer"].strip()})
        if (i + 1) % 40 == 0:
            print(f"  {i+1}/{len(tasks)}", flush=True)

    n = len(results)
    summary = {
        "n_rows": n,
        "mode_accuracy": sum(x["correct"] for x in results) / n,
        "mode_equals_longest_plateau": sum(x["mode_equals_plateau"] for x in results) / n,
        "median_plateau_len": sorted(x["plateau_len"] for x in results)[n // 2],
        "median_sweep_len": sorted(len(x["counts"]) for x in results)[n // 2],
    }
    json.dump({"summary": summary, "rows": results}, open(OUT, "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
