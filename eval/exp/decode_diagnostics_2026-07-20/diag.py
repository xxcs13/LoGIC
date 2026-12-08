"""0-GPU decode diagnostics + log-space variant triage (CPU only).

Reads real-deployment dumps with stashed z_full/z_prior letter logits, reproduces the deployed
selfnorm decode offline (calibration gate), then runs Part-1 diagnostics and Part-2 LS variants.
Read-only on dumps and module code. No adoption language -- triage numbers vs the pre-registered bar.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""      # CPU only, before torch import
import json
import math
import torch

torch.set_grad_enabled(False)
import sys
sys.path.insert(0, "/share/LoGIC")
from utils.decode.selfnorm import selfnorm_decide   # the deployed decoder (calibration ground truth)

DUMPS = [
    ("A", "MLVU",  "Q2.5", "/share/LoGIC/eval/exp/mlvu_own_baseline_2026-07-17/qwenvl25_7b/mlvu/output.json"),
    ("C", "VMME",  "Q2.5", "/share/LoGIC/eval/exp/videomme_own_baseline_qwen25vl_2026-07-18/qwenvl25_7b/videomme/output.json"),
    ("D", "VMME",  "Q2VL", "/share/LoGIC/eval/exp/videomme_own_baseline_qwen2vl_2026-07-18/qwenvl2_7b/videomme/output.json"),
]


def load(path):
    d = json.load(open(path))
    seen = set()
    out = []
    for r in d:                                  # dedup (video_name, question) keep-first
        k = (r.get("video_name"), r.get("question"))
        if k in seen:
            continue
        seen.add(k)
        out.append(r)
    return out


def quart(x):
    t = torch.tensor(sorted(x), dtype=torch.float64)
    return (float(t.quantile(0.25)), float(t.median()), float(t.quantile(0.75)))


# ----- generic selfnorm-structured decoder -----------------------------------------------------
# score_full / score_prior: the z used for argmax / evidence / ordering.
# sigma: significance unit (scalar).  plaus_logits: logits whose softmax defines the plausibility floor.
# Returns (idx_or_None, arm, stat) where arm in {'agree','disagree',None} and stat is the firing statistic.
def decide(score_full, score_prior, sigma, plaus_logits):
    base = int(score_full.argmax())
    evidence = score_full - score_prior
    if base == int(score_prior.argmax()):
        f = torch.softmax(plaus_logits, dim=-1)
        plausible = f >= f.mean()
        scored = torch.where(plausible, evidence, torch.full_like(evidence, float("-inf")))
        cand = int(scored.argmax())
        stat = float(evidence[cand] - evidence[base]) / sigma
        if cand != base and stat > 1.0:
            return cand, "agree", stat
        return None, "agree", stat
    order = torch.argsort(score_full, descending=True)
    t1, t2 = int(order[0]), int(order[1])
    stat = float(score_full[t1] - score_full[t2]) / sigma
    if stat < 1.0 and float(evidence[t2]) > float(evidence[t1]) and float(evidence[t2]) > 0.0:
        return t2, "disagree", stat
    return None, "disagree", stat


def cfg_selfnorm(zf, zp):
    sigma = float(zf.std(unbiased=False).clamp_min(1e-9))
    return decide(zf, zp, sigma, zf)


def cfg_ls(zf, zp):
    zfp = torch.log_softmax(zf, dim=-1)
    zpp = torch.log_softmax(zp, dim=-1)
    sigma = float(zfp.std(unbiased=False).clamp_min(1e-9))
    return decide(zfp, zpp, sigma, zf)         # plaus via softmax(zf) == softmax(log_softmax(zf))


def cfg_ls_sigmae(zf, zp):
    zfp = torch.log_softmax(zf, dim=-1)
    zpp = torch.log_softmax(zp, dim=-1)
    ep = zfp - zpp
    sigma = float(ep.std(unbiased=False).clamp_min(1e-9))
    return decide(zfp, zpp, sigma, zf)


def new_letter(row, idx):
    return row["letters"][idx] if idx is not None else row["pred_base"]


def score_variant(rows, cfg):
    """Returns per-row list of dicts: new letter, changed/fixed/broken, arm, stat, idx."""
    res = []
    for r in rows:
        zf = torch.tensor(r["z_full"], dtype=torch.float32)
        zp = torch.tensor(r["z_prior"], dtype=torch.float32)
        idx, arm, stat = cfg(zf, zp)
        nl = new_letter(r, idx)
        pb = r["pred_base"]
        ans = r["answer"]
        changed = nl != pb
        res.append(dict(new=nl, changed=changed, arm=arm, stat=stat, idx=idx,
                        fixed=changed and nl == ans and pb != ans,
                        broken=changed and pb == ans and nl != ans))
    return res


lines = []
def P(s=""):
    print(s)
    lines.append(s)


# =============================== CALIBRATION GATE ================================================
P("# Decode diagnostics + log-space variant triage  (2026-07-20, CPU-only)\n")
P("## Calibration gate (offline selfnorm @ lambda=1 must reproduce pred_holistic)\n")
data = {}
tot_match = tot_rows = 0
P("| dump | rows | matched pred_holistic |")
P("|------|-----:|----------------------:|")
for tag, bench, model, path in DUMPS:
    rows = load(path)
    data[tag] = (bench, model, rows)
    m = 0
    for r in rows:
        zf = torch.tensor(r["z_full"], dtype=torch.float32)
        zp = torch.tensor(r["z_prior"], dtype=torch.float32)
        idx = selfnorm_decide(zf, zp)
        pred = r["letters"][idx] if idx is not None else r["pred_base"]
        if pred == r["pred_holistic"]:
            m += 1
    tot_match += m; tot_rows += len(rows)
    P(f"| {tag} {bench} {model} | {len(rows)} | {m}/{len(rows)} |")
P(f"| **TOTAL** | **{tot_rows}** | **{tot_match}/{tot_rows}** |")
P("")
if tot_match != tot_rows:
    P(f"!! CALIBRATION FAILED ({tot_match}/{tot_rows}) -- loader mismatch, downstream numbers suspect.\n")


# =============================== PART 1 DIAGNOSTICS ==============================================
P("## Part 1 — diagnostics\n")

# ---- a. cross-pass scale ----
P("### 1a. Cross-pass scale  (std z_full vs std z_prior; mean shift; std correlation)\n")
P("| dump | med std(zf) [Q1,Q3] | med std(zp) [Q1,Q3] | med mean(zf)-mean(zp) [Q1,Q3] | corr(std_zf,std_zp) |")
P("|------|--------------------|--------------------|-------------------------------|---------------------|")
for tag, (bench, model, rows) in data.items():
    sf, sp, mshift = [], [], []
    for r in rows:
        zf = torch.tensor(r["z_full"], dtype=torch.float64)
        zp = torch.tensor(r["z_prior"], dtype=torch.float64)
        sf.append(float(zf.std(unbiased=False)))
        sp.append(float(zp.std(unbiased=False)))
        mshift.append(float(zf.mean() - zp.mean()))
    a = torch.tensor(sf); b = torch.tensor(sp)
    corr = float(torch.corrcoef(torch.stack([a, b]))[0, 1])
    qf = quart(sf); qp = quart(sp); qm = quart(mshift)
    P(f"| {tag} | {qf[1]:.2f} [{qf[0]:.2f},{qf[2]:.2f}] | {qp[1]:.2f} [{qp[0]:.2f},{qp[2]:.2f}] | "
      f"{qm[1]:+.2f} [{qm[0]:+.2f},{qm[2]:+.2f}] | {corr:+.3f} |")
P("")

# ---- b. e-offset ----
P("### 1b. e-offset  (per-row mean(e)=mean(z_full - z_prior) distribution)\n")
P("| dump | med mean(e) [Q1,Q3] | share mean(e)>0 |")
P("|------|--------------------|-----------------|")
for tag, (bench, model, rows) in data.items():
    me = []
    for r in rows:
        zf = torch.tensor(r["z_full"], dtype=torch.float64)
        zp = torch.tensor(r["z_prior"], dtype=torch.float64)
        me.append(float((zf - zp).mean()))
    q = quart(me)
    pos = sum(1 for v in me if v > 0) / len(me)
    P(f"| {tag} | {q[1]:+.3f} [{q[0]:+.3f},{q[2]:+.3f}] | {pos:.1%} |")
P("Note: mean(e) is mathematically mean(zf)-mean(zp); reported as the video-contribution offset.\n")

# ---- c. changed-row margin concentration (deployed selfnorm) ----
P("### 1c. Changed-row firing-statistic concentration (deployed selfnorm)\n")
P("agree fire stat=(e_c-e_base)/sigma (>1 fires); disagree fire stat=(z1-z2)/sigma (<1 fires).\n")
P("| dump | arm | #fires | knife-edge [1.00,1.25] | share | [0.75,1.00) |")
P("|------|-----|-------:|----------------------:|------:|------------:|")
sel_res = {}
for tag, (bench, model, rows) in data.items():
    res = score_variant(rows, cfg_selfnorm)
    sel_res[tag] = res
    for arm in ("agree", "disagree"):
        fires = [x for x in res if x["changed"] and x["arm"] == arm]
        if not fires:
            P(f"| {tag} | {arm} | 0 | - | - | - |")
            continue
        ke = sum(1 for x in fires if 1.00 <= x["stat"] <= 1.25)
        lo = sum(1 for x in fires if 0.75 <= x["stat"] < 1.00)
        P(f"| {tag} | {arm} | {len(fires)} | {ke} | {ke/len(fires):.0%} | {lo} |")
P("")

# ---- d. fidelity-mismatch overlap ----
P("### 1d. Fidelity-mismatch (argmax(z_full) != pred_base)  x  decode-changed overlap\n")
P("| dump | #mismatch | #decode-changed | overlap | overlap fixed | overlap broken |")
P("|------|----------:|----------------:|--------:|--------------:|---------------:|")
for tag, (bench, model, rows) in data.items():
    res = sel_res[tag]
    mism_idx = []
    for i, r in enumerate(rows):
        am = r["letters"][int(torch.tensor(r["z_full"]).argmax())]
        if am != r["pred_base"]:
            mism_idx.append(i)
    changed_idx = [i for i, x in enumerate(res) if x["changed"]]
    ov = set(mism_idx) & set(changed_idx)
    of = sum(1 for i in ov if res[i]["fixed"])
    ob = sum(1 for i in ov if res[i]["broken"])
    P(f"| {tag} | {len(mism_idx)} | {len(changed_idx)} | {len(ov)} | {of} | {ob} |")
P("")

# ---- e. agreement-arm autopsy on A (MLVU) ----
P("### 1e. Agreement-arm autopsy — A (MLVU, negative cell) — deployed selfnorm agree fires\n")
bench, model, rows = data["A"]
res = sel_res["A"]
agree_fires = [(i, x) for i, x in enumerate(res) if x["changed"] and x["arm"] == "agree"]
n = len(agree_fires)
gold_in_plaus = fixed = broken = neutral = 0
flip_from_correct = flip_to_wrong_endorsed = 0
for i, x in agree_fires:
    r = rows[i]
    zf = torch.tensor(r["z_full"], dtype=torch.float32)
    f = torch.softmax(zf, dim=-1)
    plausible = f >= f.mean()
    ans = r["answer"]; letters = r["letters"]
    gi = letters.index(ans) if ans in letters else None
    if gi is not None and bool(plausible[gi]):
        gold_in_plaus += 1
    if x["fixed"]:
        fixed += 1
    elif x["broken"]:
        broken += 1
        flip_from_correct += 1                 # base was correct, flipped away
    else:
        neutral += 1                           # wrong->wrong (base already wrong)
        flip_to_wrong_endorsed += 1
P(f"- agree-arm fires: {n}  (fixed {fixed} / broken {broken} / wrong->wrong {neutral})")
P(f"- gold in plausible set at fire time: {gold_in_plaus}/{n}")
P(f"- break pattern: flipped AWAY from a correct base = {flip_from_correct}; "
  f"base already wrong, moved to another wrong video-endorsed option = {flip_to_wrong_endorsed}")
P("")


# =============================== PART 2 VARIANT TRIAGE ===========================================
P("## Part 2 — log-space variant triage\n")
P("Metrics: decode stage only (new letter vs pred_base); operators NOT re-applied.\n")

def summarize(res):
    ch = sum(x["changed"] for x in res)
    fx = sum(x["fixed"] for x in res)
    bk = sum(x["broken"] for x in res)
    return ch, fx, bk, fx - bk

variants = [("selfnorm (deployed)", cfg_selfnorm),
            ("LS (sigma=std log_softmax zf)", cfg_ls),
            ("LS-sigma_e (sigma=std e')", cfg_ls_sigmae)]

all_res = {tag: {} for tag in data}
P("| variant | dump | n_changed | fixed | broken | net |")
P("|---------|------|----------:|------:|-------:|----:|")
for name, cfg in variants:
    for tag, (bench, model, rows) in data.items():
        res = score_variant(rows, cfg)
        all_res[tag][name] = res
        ch, fx, bk, net = summarize(res)
        P(f"| {name} | {tag} {bench} {model} | {ch} | {fx} | {bk} | {net:+d} |")
P("")

# paired disagreement vs deployed selfnorm
sn_name = "selfnorm (deployed)"
for var_name in ["LS (sigma=std log_softmax zf)", "LS-sigma_e (sigma=std e')"]:
    P(f"### Paired disagreement: {var_name}  vs  {sn_name}\n")
    P("| dump | rows differ | var correct | selfnorm correct | both wrong (diff letters) |")
    P("|------|------------:|------------:|-----------------:|--------------------------:|")
    for tag, (bench, model, rows) in data.items():
        rv = all_res[tag][var_name]; rs = all_res[tag][sn_name]
        differ = vc = sc = bothw = 0
        for i, r in enumerate(rows):
            if rv[i]["new"] != rs[i]["new"]:
                differ += 1
                ans = r["answer"]
                vok = rv[i]["new"] == ans; sok = rs[i]["new"] == ans
                vc += vok; sc += sok
                if not vok and not sok:
                    bothw += 1
        P(f"| {tag} {bench} {model} | {differ} | {vc} | {sc} | {bothw} |")
    P("")

# pre-registered triage verdicts
P("## Part 2 — Verdicts vs pre-registered bar\n")
def net_of(tag, name):
    return summarize(all_res[tag][name])[3]
sn = {t: net_of(t, sn_name) for t in data}
for var_name in ["LS (sigma=std log_softmax zf)", "LS-sigma_e (sigma=std e')"]:
    v = {t: net_of(t, var_name) for t in data}
    # bar: net > selfnorm on BOTH VMME (C,D) AND >= selfnorm on MLVU (A)
    cond = (v["C"] > sn["C"]) and (v["D"] > sn["D"]) and (v["A"] >= sn["A"])
    verdict = "INTERESTING (passes triage)" if cond else "FAILS triage"
    P(f"- **{var_name}**: net A={v['A']:+d} (sn {sn['A']:+d}), C={v['C']:+d} (sn {sn['C']:+d}), "
      f"D={v['D']:+d} (sn {sn['D']:+d}) -> {verdict}")
P("")

open("/share/LoGIC/eval/exp/decode_diagnostics_2026-07-20/report.md", "w").write("\n".join(lines) + "\n")
print("\n[written report.md]")
