#!/usr/bin/env python
"""FALSIFIER 2, DESIGN #2 - P4.B order from run-topology, run-START anchor variant
(order rows, both benchmarks, 0-GPU CPU-only).

Thin variant of p4b_runanchor.py (design #1, MIDPOINT anchor, form-killed on MLVU: net -1,
3 breaks were knife-edge link flips within ~0.01 of the 0.5 gate). ONLY the anchor definition
changes -- everything else (null construction, best-run selection, argmax fallback, p_e
distributions, link-gate function) is byte-identical to design #1.

Deployed operator (utils/event_order, --eo_gate link): per event e, PE text-frame relevance
profile r_e over frames; p_e = softmax(zscore(r_e)); anchor = argmax(r_e); sort by anchors ->
derived order pi; candidate permutation by min Kendall-tau; override iff min adjacent
P(a<b) > 0.5 AND strict anchor gaps > 0 (gate.py::should_override_link).

Design #2 variant (principal-researcher-fixed, NOT tuned): anchor = START (first frame index)
of the event's BEST above-null run - the contiguous frame interval where r_e - mean(r_e) > tau
(per-video isotropic null, 64 dirs seed 0, k=1 form on the frame cloud); "best" = run with the
highest mean r_e; no above-null run -> fall back to argmax anchor. p_e distributions and the
link-gate FUNCTION are UNCHANGED - only the sort anchor and the strict-gap check use run-start
anchors (so the derived order pi and its link value follow the new anchors, but softmax dists
are the deployed ones).

Reuses deployed module code (parse_order, localize_events, derived_order, match_candidate,
min_separation, order_link, should_override_link). Reads cached PE frame embeddings; embeds
event text with the PE text tower ON CPU. Read-only on module code and dumps.

Run:
  CUDA_VISIBLE_DEVICES="" PE_TEXT_ONLY=1 PYTHONPATH=/share/LoGIC \
    /share/miniconda3/envs/pe/bin/python p4b_runstart.py
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("PE_TEXT_ONLY", "1")

import json
import numpy as np
import torch
torch.set_num_threads(8)

from utils.event_order import (parse_order, derived_order, match_candidate,
                               order_link, should_override_link)
from utils.event_order.aggregate import kendall_tau, min_separation
from utils.pe_rag.index import video_frame_embeddings
from utils.pe_rag.encoder import embed_text

MODEL_ID = "PE-Core-L14-336"
STRIDE = 2
OUT = "eval/exp/p4bc_falsifiers_2026-07-20"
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


def frame_cloud_tau(emb):
    """Per-video isotropic null on the frame cloud: 64 seed-0 unit directions, k=1 (max) prominence.
    tau = mean over dirs of (max_frame proj - mean_frame proj) -- same construction as segment.py's null."""
    F = emb / (emb.norm(dim=-1, keepdim=True) + 1e-6)
    g = torch.Generator().manual_seed(0)
    u = torch.randn(F.shape[1], 64, generator=g)
    u = u / u.norm(dim=0, keepdim=True)
    nr = (F @ u).float().numpy()                       # [F, 64]
    return float((nr.max(0) - nr.mean(0)).mean())


def best_run_start(r, tau):
    """Row index of the START of the best above-null contiguous run of profile r (numpy [F]).
    'on' = r - mean(r) > tau; best = highest-mean run. Returns (start_row, argmax_in_best_run_bool)
    or (argmax_row, None) when there is NO above-null run (fallback anchor = argmax).
    Identical run construction/selection to design #1 (best_run_midpoint) -- only the returned
    anchor position within the chosen run differs (start vs midpoint)."""
    on = (r - r.mean()) > tau
    amax = int(np.argmax(r))
    if not on.any():
        return amax, None
    runs, i, n = [], 0, len(on)
    while i < n:
        if on[i]:
            j = i
            while j + 1 < n and on[j + 1]:
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1
    best = max(runs, key=lambda ij: r[ij[0]:ij[1] + 1].mean())
    start = best[0]
    argmax_in_best = best[0] <= amax <= best[1]
    return start, argmax_in_best


def process(rows, name):
    print(f"\n########## {name} : {len(rows)} order rows ##########")
    recs = []
    for k, r in enumerate(rows):
        events, cand = parse_order(r["question"], r["candidates"])
        # ---- shared PE substrate (cached frames + CPU text tower) ----
        emb, idx = video_frame_embeddings(r["video_name"], None, stride=STRIDE, model_id=MODEL_ID)
        idx_list = idx.tolist() if hasattr(idx, "tolist") else list(idx)
        event_ids = sorted(events)
        text_emb = embed_text([events[e] for e in event_ids], model_id=MODEL_ID, device="cpu")
        sims_t = text_emb @ emb.T                       # [N, F] torch -- identical to localize_events' sims
        sims = sims_t.float().numpy()

        # ---- deployed path (faithful re-derivation of localize_events + link gate) ----
        # localize_events: positions[e] = idx_list[argmax(sims[e])]; dists = softmax(zscore(sims[e]))
        pos_dep = {e: int(idx_list[int(sims_t[i].argmax())]) for i, e in enumerate(event_ids)}
        dists = {e: torch.softmax((sims_t[i].float() - sims_t[i].float().mean())
                                  / (sims_t[i].float().std() + 1e-6), dim=-1)
                 for i, e in enumerate(event_ids)}
        order_dep = derived_order(pos_dep)
        grounded_dep = match_candidate(cand, order_dep)
        link_dep = order_link(dists, order_dep)
        fired_dep = should_override_link(grounded_dep, r["pred_holistic"], link_dep, pos_dep)
        pred_dep = grounded_dep if fired_dep else r["pred_holistic"]

        # ---- variant path: run-START anchors, SAME dists & gate function ----
        tau = frame_cloud_tau(emb)
        pos_var, argmax_in_run = {}, []
        for i, e in enumerate(event_ids):
            start_row, flag = best_run_start(sims[i], tau)
            pos_var[e] = int(idx_list[start_row])
            argmax_in_run.append(flag)
        order_var = derived_order(pos_var)
        grounded_var = match_candidate(cand, order_var)
        link_var = order_link(dists, order_var)        # dists UNCHANGED (deployed softmax profiles)
        fired_var = should_override_link(grounded_var, r["pred_holistic"], link_var, pos_var)
        pred_var = grounded_var if fired_var else r["pred_holistic"]

        # (b) anchor agreement
        n_ev = len(event_ids)
        # argmax landing inside the chosen best above-null run (None -> fallback event, counts as trivially same)
        same_run = sum(1 for f in argmax_in_run if f is not False)  # True or None (fallback) count as "same"
        rank_dep = {e: i for i, e in enumerate(order_dep)}
        rank_var = {e: i for i, e in enumerate(order_var)}
        rank_same = sum(1 for e in event_ids if rank_dep[e] == rank_var[e])
        # (c) derived-order agreement: kendall-tau discordant pairs between the two derived orders
        ktau = kendall_tau(order_var, order_dep)

        recs.append(dict(
            video=r["video_name"], gold=r["answer"], holistic=r["pred_holistic"],
            dump_pred=r["pred"], dump_override=r.get("override_by"),
            grounded_dep=grounded_dep, grounded_var=grounded_var,
            link_dep=round(link_dep, 4), link_var=round(link_var, 4),
            minsep_dep=min_separation(pos_dep), minsep_var=min_separation(pos_var),
            fired_dep=bool(fired_dep), fired_var=bool(fired_var),
            pred_dep=pred_dep, pred_var=pred_var,
            ktau=ktau, n_events=n_ev, same_run=same_run, rank_same=rank_same, abstain=False,
        ))
        if (k + 1) % 60 == 0:
            print(f"  ..{k+1}/{len(rows)}")
    return recs


def report(recs, name, dump_fired_set):
    live = [x for x in recs if not x["abstain"]]
    # (a) reproduction of deployed decisions
    dep_fired = set(x["video"] + "|" + str(i) for i, x in enumerate(recs) if x["fired_dep"])
    # match against dump override_by=='event_order'
    repro_fired = [x for x in recs if x["fired_dep"]]
    dump_fired = [x for x in recs if x["dump_override"] == "event_order"]
    # a fired-dep row reproduces if its pred_dep equals the dump pred AND it is a dump-fired row
    fired_match = 0
    for x in recs:
        dump_is_fired = (x["dump_override"] == "event_order")
        if x["fired_dep"] == dump_is_fired:
            if not x["fired_dep"] or x["pred_dep"] == x["dump_pred"]:
                fired_match += 1
    print(f"\n[{name}] (a) REPRODUCTION of deployed link-gate decisions:")
    print(f"    deployed fired (reproduced): {len(repro_fired)}  | dump event_order overrides: {len(dump_fired)}")
    print(f"    fire-decision + pred agreement with dump: {fired_match}/{len(recs)} "
          f"({100*fired_match/len(recs):.2f}%)")
    # explicit: does reproduced fired set == dump fired set (by row)?
    set_match = sum(1 for x in recs if x["fired_dep"] == (x["dump_override"] == "event_order"))
    print(f"    per-row fire-set match: {set_match}/{len(recs)}")

    # (b) anchor agreement
    tot_ev = sum(x["n_events"] for x in live)
    tot_same_run = sum(x["same_run"] for x in live)
    tot_rank_same = sum(x["rank_same"] for x in live)
    print(f"[{name}] (b) ANCHOR agreement over {tot_ev} events:")
    print(f"    argmax lands in chosen best above-null run (or fallback): {tot_same_run}/{tot_ev} "
          f"({100*tot_same_run/tot_ev:.1f}%)")
    print(f"    same rank position in derived order: {tot_rank_same}/{tot_ev} "
          f"({100*tot_rank_same/tot_ev:.1f}%)")

    # (c) derived-order agreement
    kt = np.array([x["ktau"] for x in live], float)
    identical = sum(1 for x in live if x["ktau"] == 0)
    print(f"[{name}] (c) DERIVED-ORDER agreement (Kendall-tau discordant pairs, dep vs var):")
    print(f"    identical order: {identical}/{len(live)} ({100*identical/len(live):.1f}%)  "
          f"mean tau={kt.mean():.3f}  max tau={kt.max():.0f}")

    # (d) gate-fire sets
    fd = [x for x in recs if x["fired_dep"]]
    fv = [x for x in recs if x["fired_var"]]
    overlap = [x for x in recs if x["fired_dep"] and x["fired_var"]]
    either = [x for x in recs if x["fired_dep"] or x["fired_var"]]
    print(f"[{name}] (d) GATE-FIRE sets: deployed={len(fd)}  variant={len(fv)}  "
          f"overlap={len(overlap)}  union={len(either)}")

    # (e) recover / break variant-vs-deployed
    def rb(subset):
        recover = [x for x in subset if x["pred_var"] == x["gold"] and x["pred_dep"] != x["gold"]]
        break_ = [x for x in subset if x["pred_dep"] == x["gold"] and x["pred_var"] != x["gold"]]
        return recover, break_
    rec_e, brk_e = rb(either)
    rec_b, brk_b = rb(overlap)
    print(f"[{name}] (e) RECOVER/BREAK (variant vs deployed):")
    print(f"    on rows fired under EITHER ({len(either)}): recover={len(rec_e)} break={len(brk_e)} "
          f"net={len(rec_e)-len(brk_e)}")
    print(f"    on rows fired under BOTH  ({len(overlap)}): recover={len(rec_b)} break={len(brk_b)} "
          f"net={len(rec_b)-len(brk_b)}")
    for tag, lst in (("RECOVER", rec_e), ("BREAK", brk_e)):
        for x in lst:
            print(f"      [{tag}] {x['video']:>16} dep={x['pred_dep']}(fire={x['fired_dep']}) "
                  f"var={x['pred_var']}(fire={x['fired_var']}) gold={x['gold']} "
                  f"linkD={x.get('link_dep')} linkV={x.get('link_var')} ktau={x['ktau']}")
    return dict(name=name, n=len(recs), abstain=len(recs) - len(live),
                repro_fireset_match=set_match, fired_dep=len(fd), fired_var=len(fv),
                overlap=len(overlap), union=len(either),
                recover_either=len(rec_e), break_either=len(brk_e),
                net_either=len(rec_e) - len(brk_e),
                recover_both=len(rec_b), break_both=len(brk_b),
                identical_order=identical, mean_ktau=float(kt.mean()))


def main():
    mlvu = dedup(json.load(open(MLVU)))
    mlvu_ord = [r for r in mlvu if r["task_type"] == "order" and parse_order(r["question"], r["candidates"])[1]]
    vmme = dedup(json.load(open(VMME)))
    vmme_ord = [r for r in vmme if parse_order(r["question"], r["candidates"])[1]]

    mlvu_recs = process(mlvu_ord, "MLVU")
    vmme_recs = process(vmme_ord, "VideoMME")

    sm = report(mlvu_recs, "MLVU", None)
    sv = report(vmme_recs, "VideoMME", None)

    # ---- PRE-REGISTERED KILL (MLVU only) ----
    killed = sm["net_either"] < 0
    verdict = "KILLED" if killed else "SURVIVES"
    print("\n" + "=" * 72)
    print(f"F2 DESIGN#2 (run-START anchor) PRE-REGISTERED VERDICT: {verdict}")
    print(f"  MLVU net(recover-break) on fired-under-either rows = {sm['net_either']} "
          f"(recover={sm['recover_either']} break={sm['break_either']})  [kill iff < 0]")
    print(f"  VideoMME (CONTEXT only, not part of kill): net={sv['net_either']} "
          f"(recover={sv['recover_either']} break={sv['break_either']})")
    print("=" * 72)

    for recs, fn in ((mlvu_recs, "p4b2_mlvu_records.json"), (vmme_recs, "p4b2_vmme_records.json")):
        json.dump(recs, open(os.path.join(OUT, fn), "w"), indent=1)
    json.dump(dict(mlvu=sm, videomme=sv, verdict=verdict),
              open(os.path.join(OUT, "p4b2_summary.json"), "w"), indent=1)
    print(f"\n[saved] {OUT}/p4b2_*.json")


if __name__ == "__main__":
    main()
