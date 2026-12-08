#!/usr/bin/env python
"""FALSIFIER 1 - P4.C count persistence (MLVU count rows, exact, 0-GPU CPU-only).

Deployed operator: count = MODE over g in [3, min(G,60)] of contiguous above-null on-run counts
(utils/recur_count/segment.py::scene_run_count), mapped to nearest numeric option; deployed cell 166/206.

Variant (principal-researcher-fixed, NOT tuned): candidate count value's score = length of the LONGEST
CONTIGUOUS granularity interval over which the run-count equals that value; pick argmax; ties broken by the
plateau reached FIRST from g=3 (coarser scale). Everything else identical (same sweep runs, same nearest-option
mapping, options NEVER influence the sweep).

Reuses the deployed module code (utils.recur_count.*) - imports its functions, does not re-implement the run
count. Reads the cached PE frame embeddings (graphs/pe_index) and embeds event text with the PE text tower ON
CPU. Read-only on module code and dumps.

Run:
  CUDA_VISIBLE_DEVICES="" PE_TEXT_ONLY=1 /share/miniconda3/envs/pe/bin/python p4c_persistence.py
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""          # CPU-ONLY hard guard (before torch import)
os.environ.setdefault("PE_TEXT_ONLY", "1")        # drop PE vision tower (RAM); frame embeds come from cache

import json
from collections import Counter

import numpy as np
import torch
torch.set_num_threads(8)

# ---- deployed module code (reused, not re-implemented) ----
from utils.recur_count import is_recurrence_count, event_phrase, numeric_options, count_to_letter
from utils.recur_count.segment import _scene_relevance_runs, scene_run_count
from utils.pe_rag.index import video_frame_embeddings
from utils.pe_rag.encoder import embed_text

DUMP = "eval/exp/mlvu_own_baseline_2026-07-17/qwenvl25_7b/mlvu/output.json"
MODEL_ID = "PE-Core-L14-336"
STRIDE = 2
OUT = "eval/exp/p4bc_falsifiers_2026-07-20"


def load_count_rows():
    d = json.load(open(DUMP))
    seen, rows = set(), []
    for r in d:                                   # dedup (video_name, question) keep-first -> 2170
        k = (r["video_name"], r["question"])
        if k in seen:
            continue
        seen.add(k)
        rows.append(r)
    return [r for r in rows if r["task_type"] == "count"]


def sweep_counts(video_name, event_emb):
    """Replicate scene_run_count's sweep EXACTLY, returning the ordered counts list (g=3..gmax).
    mode = Counter(counts).most_common(1)[0][0] reproduces the deployed count bit-identically."""
    emb, idx = video_frame_embeddings(video_name, None, stride=STRIDE, model_id=MODEL_ID)
    emb = emb.float()
    E = emb / (emb.norm(dim=-1, keepdim=True) + 1e-6)
    adj = (E[:-1] * E[1:]).sum(-1)
    natural = int((adj < adj.median() - adj.std()).sum())
    gmax = max(4, min(natural, 60))
    counts = [_scene_relevance_runs(emb, idx, event_emb, g) for g in range(3, gmax + 1)]
    return counts, emb, idx


def mode_count(counts):
    return Counter(counts).most_common(1)[0][0]


def maximal_runs(counts):
    """List of (value, run_length, start_index) for each maximal contiguous run in order."""
    runs, i = [], 0
    while i < len(counts):
        j = i
        while j + 1 < len(counts) and counts[j + 1] == counts[i]:
            j += 1
        runs.append((counts[i], j - i + 1, i))
        i = j + 1
    return runs


def variant_count(counts):
    """Longest-plateau value; ties -> plateau reached first from g=3 (smallest start index)."""
    runs = maximal_runs(counts)
    best = max(runs, key=lambda r: (r[1], -r[2]))   # max length; tie -> earliest start
    return best[0], best[1]                          # (chosen value, its plateau length)


def chosen_value_plateau_len(counts, value):
    """Longest contiguous plateau length for `value` within counts (0 if value absent)."""
    best = 0
    for v, L, _ in maximal_runs(counts):
        if v == value:
            best = max(best, L)
    return best


def null_direction_k1():
    """First of the 64 seed-0 isotropic unit directions (same construction as segment.py's null, k=1).
    Frame embeddings are D=1024; segment builds the null in scene-embedding space with the same D."""
    g = torch.Generator().manual_seed(0)
    u = torch.randn(1024, 64, generator=g)
    u = u / u.norm(dim=0, keepdim=True)
    return u[:, 0]


def main():
    rows = load_count_rows()
    print(f"[load] count rows (deduped): {len(rows)}")

    null_dir = null_direction_k1()

    recs = []
    for i, r in enumerate(rows):
        fires = is_recurrence_count(r["question"], router="extended") and bool(numeric_options(r["candidates"]))
        ep = event_phrase(r["question"])
        event_emb = embed_text([ep], model_id=MODEL_ID, device="cpu")[0]
        counts, emb, idx = sweep_counts(r["video_name"], event_emb)
        mc = mode_count(counts)
        vc, vplen = variant_count(counts)
        mode_letter = count_to_letter(mc, r["candidates"])
        var_letter = count_to_letter(vc, r["candidates"])
        # deployed operator reconstruction: fires -> mode_letter (letter always non-None here), else holistic
        repro_pred = mode_letter if (fires and mode_letter is not None) else r["pred_holistic"]
        var_pred = var_letter if (fires and var_letter is not None) else r["pred_holistic"]
        # diagnostic (d): plateau length of chosen (variant) count vs null-direction sweep
        null_counts, _, _ = sweep_counts(r["video_name"], null_dir)
        null_best = variant_count(null_counts)[1]     # null's own longest plateau length
        chosen_plateau = chosen_value_plateau_len(counts, vc)
        recs.append(dict(
            i=i, video=r["video_name"], fires=fires, event=ep,
            gold=r["answer"], dump_pred=r["pred"], pred_holistic=r["pred_holistic"],
            override_by=r.get("override_by"),
            counts=counts, mode=mc, variant=vc, variant_plateau=vplen,
            mode_letter=mode_letter, var_letter=var_letter,
            repro_pred=repro_pred, var_pred=var_pred,
            chosen_plateau_len=chosen_plateau, null_best_plateau=null_best,
        ))
        if (i + 1) % 50 == 0:
            print(f"  ..{i+1}/{len(rows)}")

    # ---- (a) reproduction check ----
    repro_match = sum(1 for x in recs if x["repro_pred"] == x["dump_pred"])
    repro_correct = sum(1 for x in recs if x["repro_pred"] == x["gold"])
    dump_correct = sum(1 for x in recs if x["dump_pred"] == x["gold"])
    print(f"\n(a) REPRODUCTION: reconstructed pred == dump pred on {repro_match}/{len(recs)} "
          f"({100*repro_match/len(recs):.2f}%)")
    print(f"    reconstructed cell {repro_correct}/{len(recs)}  |  dump cell {dump_correct}/{len(recs)}")

    # ---- (b) variant cell accuracy ----
    var_correct = sum(1 for x in recs if x["var_pred"] == x["gold"])
    print(f"\n(b) VARIANT cell accuracy: {var_correct}/{len(recs)}")

    # ---- (c) rows where variant differs from mode ----
    diff = [x for x in recs if x["var_letter"] != x["mode_letter"]]
    recover = [x for x in diff if x["var_pred"] == x["gold"] and x["dump_pred"] != x["gold"]]
    break_ = [x for x in diff if x["dump_pred"] == x["gold"] and x["var_pred"] != x["gold"]]
    both_wrong = [x for x in diff if x["dump_pred"] != x["gold"] and x["var_pred"] != x["gold"]]
    both_right = [x for x in diff if x["dump_pred"] == x["gold"] and x["var_pred"] == x["gold"]]
    print(f"\n(c) rows where variant count-letter differs from mode: {len(diff)}")
    print(f"    RECOVER (mode wrong -> variant right): {len(recover)}")
    print(f"    BREAK   (mode right -> variant wrong): {len(break_)}")
    print(f"    both wrong (changed but still wrong): {len(both_wrong)}")
    print(f"    both right (changed option, still right): {len(both_right)}")
    print(f"    net recover-break = {len(recover) - len(break_)}")
    for tag, lst in (("RECOVER", recover), ("BREAK", break_), ("both_wrong", both_wrong), ("both_right", both_right)):
        for x in lst:
            print(f"      [{tag}] {x['video']:>16} mode={x['mode']}({x['mode_letter']}) "
                  f"var={x['variant']}({x['var_letter']}) gold={x['gold']} vplen={x['variant_plateau']} "
                  f"ev='{x['event']}'")

    # ---- (d) diagnostic: chosen-count plateau vs null-direction plateau ----
    cp = np.array([x["chosen_plateau_len"] for x in recs], float)
    nb = np.array([x["null_best_plateau"] for x in recs], float)
    def dist(a):
        return dict(mean=float(a.mean()), median=float(np.median(a)),
                    p10=float(np.percentile(a, 10)), p90=float(np.percentile(a, 90)),
                    min=float(a.min()), max=float(a.max()))
    print("\n(d) DIAGNOSTIC (no gating): chosen-count plateau length vs isotropic-null-direction best plateau")
    print(f"    chosen-count plateau : {dist(cp)}")
    print(f"    null-direction best  : {dist(nb)}")
    print(f"    fraction chosen >= null: {float((cp >= nb).mean()):.3f}  |  chosen > null: {float((cp > nb).mean()):.3f}")

    # ---- PRE-REGISTERED KILL ----
    reads_options = False   # by construction: sweep never sees candidates; options only in count_to_letter
    killed = (var_correct < 166) or reads_options
    verdict = "KILLED" if killed else "SURVIVES"
    print("\n" + "=" * 70)
    print(f"F1 PRE-REGISTERED VERDICT: {verdict}")
    print(f"  variant cell {var_correct}/206  (kill iff <166 or reads option info during sweep)")
    print(f"  reads_options_during_sweep = {reads_options}")
    print("=" * 70)

    # ---- persist raw records ----
    slim = [{k: v for k, v in x.items() if k != "counts"} | {"counts": x["counts"]} for x in recs]
    json.dump(slim, open(os.path.join(OUT, "p4c_records.json"), "w"), indent=1)
    summary = dict(
        n=len(recs), repro_match=repro_match, repro_cell=repro_correct, dump_cell=dump_correct,
        variant_cell=var_correct, n_diff=len(diff), recover=len(recover), break_=len(break_),
        both_wrong=len(both_wrong), both_right=len(both_right), verdict=verdict,
        chosen_plateau=dist(cp), null_plateau=dist(nb),
    )
    json.dump(summary, open(os.path.join(OUT, "p4c_summary.json"), "w"), indent=1)
    print(f"\n[saved] {OUT}/p4c_records.json  {OUT}/p4c_summary.json")


if __name__ == "__main__":
    main()
