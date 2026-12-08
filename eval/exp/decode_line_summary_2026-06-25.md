# Decode-line summary (AG-MCD / MEC-RUF + JSD-adaptive / OL-CD) — 2026-06-25

Agreement-gated decode applied after the holistic answer on both pipeline paths. Pure logit arithmetic over the
answer-step letter logits — the VLM never re-decides — so **offline re-scoring of recorded `z_full`/`z_prior` ==
exact real deployment** (verified: 0 mismatches vs `result.json`). Plug-and-play, training-free, flag-off
byte-identical.

## What ships (utils/logic.py `_agmcd_decide` → `_agmcd_resolve` / `_agmcd_agree_score`; flags in utils/config.py)
Gate: AGREE = argmax(z_full)==argmax(z_prior); DISAGREE otherwise. DISAGREE arm = MEC-RUF runner-up flip
(`--agmcd_mecruf`). AGREE arm chosen by `--agmcd_mode`:
- `softmax`  (default): `softmax(z_full) − λ·softmax(z_prior)` + β floor. **Byte-identical** to the original deploy.
- `jsd_logit` (robust default for the method): `(1+a)·z_full − a·z_prior`, `a = α0·min(1, JSD(f,p)/j0)`. One global
  divergence-adaptive α. Params `--agmcd_alpha0` (def 0.6), `--agmcd_j0` (def 0.1).
- `olcd` (**novel, this session**): Option-Localized Contrastive Decode — `(1+a_i)·z_full − a_i·z_prior`,
  `a_i = α0·g·(js_i / maxⱼ js_j)`, `g=min(1,JSD/j0)`. Each option's prior-subtraction scales with ITS share of the
  full-vs-prior JS divergence (per-option generalization of `jsd_logit`'s scalar α; no CD paper does per-option
  weights). Reuses α0/j0.
- `sid_temp`: contrast vs temperature-flattened prior (SID-style robustness comparison).

## Numbers (offline-exact = deployment; baselines reconstructed faithfully, 0 mismatch vs result.json)
Net rows vs **no-decode** baseline (VideoMME no-decode 1969/2700 = 72.93%; MLVU 1659/2175 = 76.28%):

| AGREE mode (+ MEC-RUF) | VideoMME net | MLVU net | held-out Δ (McNemar p) |
|---|---|---|---|
| softmax (original deploy) | +13 (73.41%) | −3 (76.14%) | — |
| **jsd_logit** α0=.6 j0=.1 | **+19 (73.59%)** | **+9 (76.69%)** | VMME +0.70pp (p≈.057), MLVU +0.41pp (n.s.) |
| olcd α0=.6 j0=.1 | +21 (73.78%) | +8 | VMME +0.74pp (p≈.057), MLVU +0.32pp (n.s.) |

`jsd_logit` = balanced robust default (positive on both folds of both benchmarks). `olcd` = sharper, **beats the
prior method on VideoMME** (+21 vs +19) but MLVU-weak; ablatable.

## Honest ceiling (why we stopped at the decode line for +1pp)
~13 distinct logit-only formulas were held-out-tested (per-option localized, asymmetric relu prior-inflation
demote, prob-mass shift, pairwise prior-overrule, power-iteration fixed-point, Bradley-Terry tournament,
info-gain, …). **All hit the same robust frontier: VideoMME ≈ +0.7pp, MLVU ≈ +0.4pp.** Aggressive DISAGREE gates
reach +28 on VideoMME full-data but go **negative on a held-out MLVU fold** (overfit). Oracle ceiling is huge
(+405/+271 — gold sits at rank2 constantly), so this is an **information-separability limit**, not a formula
deficit: the first-token logits don't separate "gold=rank2" from "confident-correct", and the datasets pull
opposite ways (VideoMME wants sharp/localized contrast, MLVU wants gentle/global). **+1pp on both is not
reachable by re-arithmetic on the existing z_full/z_prior** — it needs a new signal (forward-pass discriminator
over the rank2 pool, or genuinely missing frames). Decision: ship the robust decode as one component; pursue +1pp
at the system level.

## Deploy scripts (end-to-end sanity check; run when GPUs free)
`script/run_videomme_pe_agmcd_jsd.sh`, `script/run_mlvu_full_decode_jsd.sh` (jsd_logit, α0=0.6, j0=0.1).
Offline == deployment, so these are confirmation only.
