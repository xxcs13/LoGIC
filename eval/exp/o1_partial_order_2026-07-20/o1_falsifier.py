#!/usr/bin/env python
"""FALSIFIER O1 - "partial-order elimination" (order rows, both benchmarks, 0-GPU CPU-only).

Deployed operator (utils/event_order, --eo_gate link): per event e, PE text-frame relevance profile r_e over
frames; p_e = softmax(zscore(r_e)); anchor = argmax(r_e); sort by anchors -> derived order pi; candidate
permutation by min Kendall-tau; override iff min adjacent P(a<b) > 0.5 AND strict anchor gaps > 0
(gate.py::should_override_link). This gate fires ONLY when the FULL derived chain is trustworthy.

Mechanism O1 (fixed spec, NO tuning) - targets rows where the full-chain gate FAILS but individual
pairwise constraints are confident. From the UNCHANGED argmax-anchored p_e softmax distributions:
  - For every ordered event pair (a,b), P(a<b) = sum_t p_a(t) * P(tau_b > t)  -- the exact per-pair
    quantity gate.py::order_link computes (tail = 1 - cumsum(p_b); dot with p_a over rows [:-1]).
  - A pair gives a CONFIDENT CONSTRAINT "a before b" iff P(a<b) > 0.5 AND pos_dep[a] != pos_dep[b]
    (strict argmax-timestamp gap) -- the same two a-priori conditions as the deployed gate, per-pair.
  - An option is ELIMINATED iff its permutation orders some pair (b before a) that violates a confident
    "a before b" constraint.
  - FIRE only on rows where (1) the deployed link gate did NOT fire, (2) elimination leaves EXACTLY ONE
    surviving option, (3) that survivor differs from the holistic answer. Else keep holistic (no change).

Everything else (parse_order, argmax localization, softmax/zscore dists, the P(a<b) formula) is the
deployed code unchanged. Reuses deployed module code + cached PE frame embeddings + CPU text tower,
exactly as p4bc_falsifiers_2026-07-20/p4b_runanchor.py. Read-only on module code and dumps.

Run:
  CUDA_VISIBLE_DEVICES="" PE_TEXT_ONLY=1 PYTHONPATH=/share/LoGIC \
    /share/miniconda3/envs/pe/bin/python o1_falsifier.py
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("PE_TEXT_ONLY", "1")

import json
from collections import Counter
import numpy as np
import torch
torch.set_num_threads(8)

from utils.event_order import (parse_order, derived_order, match_candidate,
                               order_link, should_override_link)
from utils.event_order.aggregate import min_separation
from utils.pe_rag.index import video_frame_embeddings
from utils.pe_rag.encoder import embed_text

MODEL_ID = "PE-Core-L14-336"
STRIDE = 2
OUT = "eval/exp/o1_partial_order_2026-07-20"
MLVU = "eval/exp/mlvu_own_baseline_2026-07-17/qwenvl25_7b/mlvu/output.json"
VMME = "eval/exp/videomme_own_baseline_qwen25vl_2026-07-18/qwenvl25_7b/videomme/output.json"


def dedup(d):
    seen, rows = set(), []
    for r in d:
        k = (r["video_name"], r["question"])
        if k in seen:
            continue
        seen.add(k)
        rows.append(r)
    return rows


def pair_prob(pi, pj):
    """P(event i before event j) = sum_t p_i(t) * P(tau_j > t) -- the EXACT per-adjacent-pair quantity
    computed inside gate.py::order_link (tail = 1 - cumsum(p_j); dot p_i over rows [:-1])."""
    tail = 1.0 - torch.cumsum(pj, 0)
    return float((pi[:-1] * tail[:-1]).sum())


def process(rows, name):
    print(f"\n########## {name} : {len(rows)} order rows ##########")
    recs = []
    for k, r in enumerate(rows):
        events, cand = parse_order(r["question"], r["candidates"])
        # ---- shared PE substrate (cached frames + CPU text tower) : identical to localize_events ----
        emb, idx = video_frame_embeddings(r["video_name"], None, stride=STRIDE, model_id=MODEL_ID)
        idx_list = idx.tolist() if hasattr(idx, "tolist") else list(idx)
        event_ids = sorted(events)
        text_emb = embed_text([events[e] for e in event_ids], model_id=MODEL_ID, device="cpu")
        sims_t = text_emb @ emb.T                       # [N, F] torch -- identical to localize_events' sims

        # ---- deployed path (faithful re-derivation of localize_events + link gate) ----
        pos_dep = {e: int(idx_list[int(sims_t[i].argmax())]) for i, e in enumerate(event_ids)}
        dists = {e: torch.softmax((sims_t[i].float() - sims_t[i].float().mean())
                                  / (sims_t[i].float().std() + 1e-6), dim=-1)
                 for i, e in enumerate(event_ids)}
        order_dep = derived_order(pos_dep)
        grounded_dep = match_candidate(cand, order_dep)
        link_dep = order_link(dists, order_dep)
        fired_dep = should_override_link(grounded_dep, r["pred_holistic"], link_dep, pos_dep)
        pred_dep = grounded_dep if fired_dep else r["pred_holistic"]

        # ---- O1: confident pairwise constraints from the UNCHANGED argmax-anchored softmax dists ----
        constraints = []                                # list of (a, b) meaning "a before b" is confident
        for a in event_ids:
            for b in event_ids:
                if a == b:
                    continue
                if pos_dep[a] == pos_dep[b]:             # no strict argmax-timestamp gap -> no order info
                    continue
                if pair_prob(dists[a], dists[b]) > 0.5:
                    constraints.append((a, b))

        # eliminate options that violate any confident constraint
        survivors = []
        for L, perm in cand.items():
            rank = {e: i for i, e in enumerate(perm)}
            ok = True
            for a, b in constraints:
                if a in rank and b in rank and rank[b] < rank[a]:   # option puts b before a -> violation
                    ok = False
                    break
            if ok:
                survivors.append(L)

        n_surv = len(survivors)
        holistic = r["pred_holistic"]
        # FIRE only when deployed gate did NOT fire, exactly one survives, and it differs from holistic
        o1_fires = (not fired_dep) and n_surv == 1 and survivors[0] != holistic
        pred_o1 = survivors[0] if o1_fires else holistic
        # combined = deployed gate then O1 (O1 only touches rows deployed left at holistic)
        pred_combined = pred_dep if fired_dep else pred_o1

        recs.append(dict(
            video=r["video_name"], gold=r["answer"], holistic=holistic,
            dump_pred=r["pred"], dump_override=r.get("override_by"),
            grounded_dep=grounded_dep,
            link_dep=round(link_dep, 4), minsep_dep=min_separation(pos_dep),
            fired_dep=bool(fired_dep), pred_dep=pred_dep,
            n_events=len(event_ids), n_constraints=len(constraints),
            survivors="".join(sorted(survivors)), n_survivors=n_surv,
            o1_fires=bool(o1_fires), pred_o1=pred_o1, pred_combined=pred_combined,
        ))
        if (k + 1) % 60 == 0:
            print(f"  ..{k+1}/{len(rows)}")
    return recs


def report(recs, name):
    n = len(recs)
    # (a) reproduction of deployed link-gate decisions vs the dump
    set_match = sum(1 for x in recs if x["fired_dep"] == (x["dump_override"] == "event_order"))
    fired_match = 0
    for x in recs:
        dump_is_fired = (x["dump_override"] == "event_order")
        if x["fired_dep"] == dump_is_fired and (not x["fired_dep"] or x["pred_dep"] == x["dump_pred"]):
            fired_match += 1
    dep_fired = [x for x in recs if x["fired_dep"]]
    dump_fired = [x for x in recs if x["dump_override"] == "event_order"]
    print(f"\n[{name}] (a) REPRODUCTION of deployed link-gate decisions:")
    print(f"    deployed fired (reproduced): {len(dep_fired)}  | dump event_order overrides: {len(dump_fired)}")
    print(f"    per-row fire-set match with dump: {set_match}/{n} ({100*set_match/n:.2f}%)")
    print(f"    fire-decision + pred agreement with dump: {fired_match}/{n} ({100*fired_match/n:.2f}%)")
    mism = [x for x in recs if x["fired_dep"] != (x["dump_override"] == "event_order")]
    for x in mism:
        print(f"      [FIRE-MISMATCH] {x['video']}: recompute fired={x['fired_dep']} "
              f"link={x['link_dep']} minsep={x['minsep_dep']} dump_override={x['dump_override']}")

    # (b) fire counts + survivor-count distribution over deployed-not-fired rows
    not_fired = [x for x in recs if not x["fired_dep"]]
    o1 = [x for x in recs if x["o1_fires"]]
    surv_dist = Counter(x["n_survivors"] for x in not_fired)
    print(f"[{name}] (b) FIRE COUNTS:")
    print(f"    deployed gate fired: {len(dep_fired)}   deployed did NOT fire: {len(not_fired)}")
    print(f"    O1 additional fires: {len(o1)}")
    print(f"    survivor-count distribution over deployed-not-fired rows (before exactly-one condition):")
    for c in sorted(surv_dist):
        print(f"        {c} survivor(s): {surv_dist[c]} rows")
    # of the exactly-one-survivor rows, how many were dropped because survivor==holistic
    exactly_one = [x for x in not_fired if x["n_survivors"] == 1]
    surv_eq_hol = [x for x in exactly_one if x["survivors"] == x["holistic"]]
    print(f"    exactly-one-survivor rows: {len(exactly_one)}  "
          f"(of which survivor==holistic -> no fire: {len(surv_eq_hol)}; "
          f"survivor!=holistic -> O1 fires: {len(o1)})")

    # (c) recover / break on O1-fired rows (all left at holistic by the deployed operator)
    recover = [x for x in o1 if x["pred_o1"] == x["gold"] and x["holistic"] != x["gold"]]
    brk = [x for x in o1 if x["holistic"] == x["gold"] and x["pred_o1"] != x["gold"]]
    net = len(recover) - len(brk)
    print(f"[{name}] (c) RECOVER/BREAK on O1-fired rows ({len(o1)}):  "
          f"recover={len(recover)} break={len(brk)} net={net}")
    for tag, lst in (("RECOVER", recover), ("BREAK", brk),
                     ("NEUTRAL", [x for x in o1 if x not in recover and x not in brk])):
        for x in lst:
            print(f"      [{tag}] {x['video']:>18} holistic={x['holistic']} "
                  f"O1->{x['pred_o1']} gold={x['gold']} survivors={x['survivors']} "
                  f"n_constr={x['n_constraints']} link_dep={x['link_dep']}")

    # (d) combined vs deployed-alone accuracy over the full pool
    acc_hol = sum(1 for x in recs if x["holistic"] == x["gold"])
    acc_dep = sum(1 for x in recs if x["pred_dep"] == x["gold"])
    acc_comb = sum(1 for x in recs if x["pred_combined"] == x["gold"])
    print(f"[{name}] (d) FULL-POOL accuracy ({n} rows):")
    print(f"    holistic baseline : {acc_hol}/{n} ({100*acc_hol/n:.2f}%)")
    print(f"    deployed gate     : {acc_dep}/{n} ({100*acc_dep/n:.2f}%)  (delta vs holistic {acc_dep-acc_hol:+d})")
    print(f"    deployed + O1     : {acc_comb}/{n} ({100*acc_comb/n:.2f}%)  (delta vs deployed {acc_comb-acc_dep:+d})")

    return dict(name=name, n=n, repro_fireset_match=set_match, fired_dep=len(dep_fired),
                dump_fired=len(dump_fired), o1_fires=len(o1),
                surv_dist={str(c): surv_dist[c] for c in sorted(surv_dist)},
                exactly_one=len(exactly_one), surv_eq_holistic=len(surv_eq_hol),
                recover=len(recover), break_=len(brk), net=net,
                acc_holistic=acc_hol, acc_deployed=acc_dep, acc_combined=acc_comb)


def main():
    mlvu = dedup(json.load(open(MLVU)))
    mlvu_ord = [r for r in mlvu if r["task_type"] == "order" and parse_order(r["question"], r["candidates"])[1]]
    vmme = dedup(json.load(open(VMME)))
    vmme_ord = [r for r in vmme if parse_order(r["question"], r["candidates"])[1]]

    mlvu_recs = process(mlvu_ord, "MLVU")
    vmme_recs = process(vmme_ord, "VideoMME")

    sm = report(mlvu_recs, "MLVU")
    sv = report(vmme_recs, "VideoMME")

    # ---- PRE-REGISTERED KILL (MLVU only) ----
    killed = sm["net"] <= 0
    verdict = "KILLED" if killed else "SURVIVES"
    print("\n" + "=" * 72)
    print(f"O1 PRE-REGISTERED VERDICT: {verdict}")
    print(f"  MLVU net(recover-break) on O1-fired rows = {sm['net']} "
          f"(recover={sm['recover']} break={sm['break_']})  [KILL iff <= 0]")
    print(f"  VideoMME (CONTEXT only, not part of kill): net={sv['net']} "
          f"(recover={sv['recover']} break={sv['break_']})")
    print("=" * 72)

    for recs, fn in ((mlvu_recs, "o1_mlvu_records.json"), (vmme_recs, "o1_vmme_records.json")):
        json.dump(recs, open(os.path.join(OUT, fn), "w"), indent=1)
    json.dump(dict(mlvu=sm, videomme=sv, verdict=verdict),
              open(os.path.join(OUT, "o1_summary.json"), "w"), indent=1)
    print(f"\n[saved] {OUT}/o1_*.json")


if __name__ == "__main__":
    main()
