#!/usr/bin/env python
"""O2 FALSIFIER - VideoMME recurrence counting, Design #2 (run-denoised FRAME-level count).
0-GPU, CPU-only. Read-only on module code + dumps. One pre-registered spec, NO variants.

DESIGN #2 (FIXED; do not tune):
  1. Event phrase: deployed regex extraction utils.recur_count.count.event_phrase (strips the
     "how many times ... <event> ...?" counting scaffold). Embedded with the deployed PE text tower
     (encoder.embed_text, CPU).
  2. Frame relevance profile r = text_emb @ emb.T over the video's cached PE frame embeddings
     (stride 2) -- identical to event_order localize.py (emb & text_emb are L2-normalized -> r=cosine).
  3. Above-null per frame: (r_i - mean(r)) > tau, tau = chance_sharpness(frame_cloud, k=1)
     (utils/pe_rag/retrieve.py -- the single-homed isotropic-null primitive; segment.py calls it too).
  4. Count = # of maximal contiguous above-null runs of length >= 2 (singletons dropped as
     temporally unconfirmed -- the R3 persistence rule). NO granularity sweep (mechanism-distinct
     vs design #1's scene-sweep mode).
  5. Map to nearest numeric option via utils.recur_count.count_to_letter. Extraction-fail or
     no-numeric-options rows: NO-OP (holistic answer stands).

ROW SET: reproduce vmme_count_mass report's recurrence classification (question-text
  /how many times|how often|number of times/i -> 30) and EXCLUDE the 2 hand-flagged ratio false
  positives (price-multiplier, PS5-vs-PS2 "more powerful") -> 28 rows. Dump deduped keep-first on
  (video_name, question).

PRE-REGISTERED KILL: design #2 KILLED iff its cell <= 9/28 (not better than design #1's 9/28).
  Context (not a kill criterion): whether it beats holistic 10/28.

Run:
  CUDA_VISIBLE_DEVICES="" PE_TEXT_ONLY=1 PYTHONPATH=/share/LoGIC \
    /share/miniconda3/envs/pe/bin/python \
    eval/exp/o2_vmme_count_d2_2026-07-20/o2_falsifier.py
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("PE_TEXT_ONLY", "1")

import json
import re
import numpy as np
import torch
torch.set_num_threads(8)

from utils.pe_rag.index import video_frame_embeddings
from utils.pe_rag.encoder import embed_text
from utils.pe_rag.retrieve import chance_sharpness
from utils.recur_count import event_phrase, count_to_letter, numeric_options

MODEL_ID = "PE-Core-L14-336"
STRIDE = 2
OUT = "eval/exp/o2_vmme_count_d2_2026-07-20"
VMME = "eval/exp/videomme_own_baseline_qwen25vl_2026-07-18/qwenvl25_7b/videomme/output.json"

# vmme_count_mass report's recurrence classifier (question text only), verbatim.
RECURRENCE_RE = re.compile(r"\bhow many times\b|\bhow often\b|\bnumber of times\b", re.IGNORECASE)

# The 2 hand-flagged ratio/multiplier false positives listed in that report (matched on a stable
# substring of each). These are NOT event-recurrence counts.
EXCLUDE_SUBSTR = [
    "the price in the origin country",   # "...how many times the price in the origin country, Colombia?"
    "more powerful is the PS5",          # "...how many times more powerful is the PS5 than the PS2?"
]


def dedup(d):
    seen, rows = set(), []
    for r in d:
        k = (r["video_name"], r["question"])
        if k in seen:
            continue
        seen.add(k)
        rows.append(r)
    return rows


def count_runs_ge2(on):
    """# of maximal contiguous True runs of length >= 2 in boolean array `on`."""
    c, i, n = 0, 0, len(on)
    while i < n:
        if on[i]:
            j = i
            while j + 1 < n and on[j + 1]:
                j += 1
            if j - i + 1 >= 2:
                c += 1
            i = j + 1
        else:
            i += 1
    return c


def main():
    rows = dedup(json.load(open(VMME)))

    # ---- row set: recurrence classification (30) minus the 2 ratio FPs (-> 28) ----
    recur = [r for r in rows if RECURRENCE_RE.search(r["question"] or "")]
    def is_excluded(q):
        return any(s in (q or "") for s in EXCLUDE_SUBSTR)
    target = [r for r in recur if not is_excluded(r["question"])]
    n_excluded = len(recur) - len(target)
    print(f"recurrence rows (report classifier): {len(recur)}")
    print(f"excluded ratio FPs: {n_excluded}")
    print(f"target rows: {len(target)}")

    recs = []
    for r in target:
        q = r["question"]
        gold = r["answer"]
        holistic = r["pred_holistic"]
        cands = r["candidates"]
        phrase = event_phrase(q)
        numopts = numeric_options(cands)

        rec = dict(video=r["video_name"], question=q, gold=gold, holistic=holistic,
                   candidates=cands, phrase=phrase, numeric_options=numopts,
                   count=None, letter=None, pred_d2=holistic, noop=False, noop_reason=None,
                   correct_d2=None, correct_holistic=(holistic == gold))

        if not numopts:
            rec.update(noop=True, noop_reason="no_numeric_options")
            rec["correct_d2"] = rec["pred_d2"] == gold
            recs.append(rec)
            continue

        # ---- PE substrate (cached frames + CPU text tower); guard cache miss ----
        try:
            emb, idx = video_frame_embeddings(r["video_name"], None, stride=STRIDE, model_id=MODEL_ID)
        except Exception as e:
            rec.update(noop=True, noop_reason=f"frame_cache_miss:{type(e).__name__}")
            rec["correct_d2"] = rec["pred_d2"] == gold
            recs.append(rec)
            continue

        text_emb = embed_text([phrase], model_id=MODEL_ID, device="cpu")  # [1, D], L2-normalized
        r_prof = (text_emb @ emb.T).float().numpy()[0]                    # [F] cosine (same as localize)
        tau = chance_sharpness(emb, k=1)                                  # per-video isotropic null (k=1)
        on = (r_prof - r_prof.mean()) > tau
        count = count_runs_ge2(on)
        letter = count_to_letter(count, cands)

        rec["count"] = int(count)
        rec["tau"] = float(tau)
        rec["n_frames"] = int(len(r_prof))
        rec["n_above_null"] = int(on.sum())
        rec["letter"] = letter
        if letter is None:
            rec.update(noop=True, noop_reason="count_to_letter_none")
        else:
            rec["pred_d2"] = letter
        rec["correct_d2"] = rec["pred_d2"] == gold
        recs.append(rec)

    # ---- cells ----
    N = len(recs)
    d2_correct = sum(1 for x in recs if x["correct_d2"])
    hol_correct = sum(1 for x in recs if x["correct_holistic"])
    fired = [x for x in recs if x["pred_d2"] != x["holistic"]]   # rows d2 changed the answer
    recover = [x for x in fired if x["correct_d2"] and not x["correct_holistic"]]
    breaks = [x for x in fired if x["correct_holistic"] and not x["correct_d2"]]
    noop = [x for x in recs if x["noop"]]

    # evaluable subset = rows design #2 actually scored (not no-op)
    evaluable = [x for x in recs if not x["noop"]]
    ev_d2 = sum(1 for x in evaluable if x["correct_d2"])
    ev_hol = sum(1 for x in evaluable if x["correct_holistic"])

    summary = dict(
        N=N, design2_correct=d2_correct, holistic_correct=hol_correct, design1_correct=9,
        holistic_correct_note="15/28 on THIS 2026-07-18 own_baseline dump; task-referenced 10/28 is "
                              "from the 2026-07-16 stack (pre-dating this dump).",
        fired=len(fired), recover=len(recover), breaks=len(breaks),
        net_vs_holistic=len(recover) - len(breaks),
        noop=len(noop),
        noop_reason_breakdown={},
        evaluable_N=len(evaluable), evaluable_design2=ev_d2, evaluable_holistic=ev_hol,
        evaluable_note="13/28 rows are frame-cache-miss no-ops (no prebuilt PE index; 360/900 VideoMME "
                       "videos cached). The full-28 cell is inflated by holistic passthrough on those; "
                       "the informative signal is net recover-break on the evaluable rows.",
        count_distribution={},
        killed=None, beats_holistic=None,
    )
    from collections import Counter as _C
    summary["noop_reason_breakdown"] = dict(_C(x["noop_reason"] for x in noop))
    from collections import Counter
    cdist = Counter(x["count"] for x in recs if x["count"] is not None)
    summary["count_distribution"] = {str(k): v for k, v in sorted(cdist.items())}

    killed = d2_correct <= 9
    summary["killed"] = bool(killed)
    summary["beats_holistic"] = bool(d2_correct > hol_correct)

    # ---- console report ----
    print("\n" + "=" * 78)
    print("DESIGN #2 per-row (video | gold | holistic | count -> letter | d2 | ok | phrase)")
    print("=" * 78)
    for x in recs:
        ok = "OK " if x["correct_d2"] else "xx "
        cnt = "  -" if x["count"] is None else f"{x['count']:3d}"
        let = x["letter"] or "-"
        nz = "" if not x["noop"] else f" [NO-OP:{x['noop_reason']}]"
        print(f"{x['video']:>14} g={x['gold']} h={x['holistic']} cnt={cnt}->{let} "
              f"d2={x['pred_d2']} {ok}| {x['phrase']!r}{nz}")

    print("\n" + "=" * 78)
    print("CELLS")
    print("=" * 78)
    print(f"  design #2 correct: {d2_correct}/{N}")
    print(f"  holistic correct : {hol_correct}/{N}   (task-stated 10/28 was 2026-07-16 stack)")
    print(f"  design #1 (ref)  : 9/28")
    print(f"  no-op rows       : {len(noop)}  (holistic stands)  reasons={summary['noop_reason_breakdown']}")
    print(f"  EVALUABLE subset (design #2 actually scored): {len(evaluable)} rows")
    print(f"    design #2: {ev_d2}/{len(evaluable)}   holistic: {ev_hol}/{len(evaluable)}")
    print(f"  fired (d2 != holistic): {len(fired)}")
    print(f"  RECOVER vs holistic: {len(recover)}   BREAK: {len(breaks)}   "
          f"NET: {len(recover) - len(breaks)}")
    print(f"  run-count distribution: {summary['count_distribution']}")
    cvals = [x["count"] for x in recs if x["count"] is not None]
    if cvals:
        print(f"  run-count range: min={min(cvals)} max={max(cvals)} "
              f"mean={np.mean(cvals):.2f}  (plausible 0-10?)")
    print("\n  RECOVER rows:")
    for x in recover:
        print(f"    {x['video']:>14} g={x['gold']} h={x['holistic']} d2={x['pred_d2']} cnt={x['count']}")
    print("  BREAK rows:")
    for x in breaks:
        print(f"    {x['video']:>14} g={x['gold']} h={x['holistic']} d2={x['pred_d2']} cnt={x['count']}")

    print("\n" + "=" * 78)
    verdict = "KILLED" if killed else "SURVIVES"
    print(f"O2 PRE-REGISTERED VERDICT: {verdict}")
    print(f"  design #2 cell = {d2_correct}/{N}   [KILL iff <= 9/28]")
    print(f"  beats holistic ({hol_correct}/{N})? {summary['beats_holistic']}  (context only, not a kill)")
    print("=" * 78)

    json.dump(recs, open(os.path.join(OUT, "o2_records.json"), "w"), indent=1)
    json.dump(summary, open(os.path.join(OUT, "o2_summary.json"), "w"), indent=1)
    print(f"\n[saved] {OUT}/o2_records.json, o2_summary.json")


if __name__ == "__main__":
    main()
