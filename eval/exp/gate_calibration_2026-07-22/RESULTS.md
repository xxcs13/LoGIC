# Gate calibration & sensitivity (B-track, 0-GPU) — 2026-07-22

All three audits are offline/CPU-only re-analyses of existing deployment artifacts
(no GPU used; PE text encoder run on CPU with PE_TEXT_ONLY=1).

## 1. Decode-gate sensitivity (decode_gate_sweep.py → decode_gate_sweep.json)
Offline re-scoring of selfnorm decode on stashed z_full/z_prior, gate ∈ {0.5,0.75,1.0,1.25,1.5}
(both arms jointly and separately). Reproduction at deployed 1.0: **0 mismatches vs pred_holistic**
on all three dumps.
- VideoMME q2.5 (n=2700): off 73.81; joint sweep 74.11–74.26 (deployed 1.0 = 74.26)
- MLVU q2.5 (n=2170): off 73.69; joint sweep 73.36–73.78 (deployed 1.0 = 73.41; max at 0.5)
- VideoMME q2vl (n=2700): off 70.33; joint sweep 70.48–70.81 (deployed 1.0 = 70.59; max at 1.25)
**Verdict: flat (≤0.42pp over a 3× range); deployed value not per-cell argmax in 2/3 cells → not fitted.**

## 2. Null calibration of tau (null_calibration.py → null_calibration.json)
60 PE-routed VideoMME videos × 400 cross-video real query terms (+ word-shuffled variants).
- tau quantile in realistic-text null: mean 0.49 (real) / 0.54 (shuffled) → isotropic floor ≈ unbiased
  for real text (centred prominence cancels modality-gap offset).
- Realized admit rate of S>tau under foreign real terms: 0.51 (upper bound; foreign terms can truly match);
  shuffled 0.46. Own-term retention 0.66.
**Verdict: tau is a chance-median split (NOT small-α FPR control — paper language already reflects this);
anisotropy objection measured and refuted (no bias).**

## 3. Count plateau measurement (plateau_curves.py → plateau_curves.json)
Full granularity sweep recomputed for all 206 MLVU recurrence-count rows from cached PE index.
- mode == longest-plateau value: 98.5% of rows; modal count persists median 36 consecutive g
  (median sweep length 49). Mode accuracy 80.58% = 166/206 — **exact reproduction of deployed count**.
**Verdict: plateau is a measured property, not an analogy. Fig plateau_real.pdf shows 3 real curves
(count_98 K=3, count_64 K=4, count_46 K=2 with over-segmentation tail).**

Paper integration: sec/4_experiments.tex §"Gate Calibration and Sensitivity" + fig:plateau replaced
with measured curves.
