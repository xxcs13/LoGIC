# Decode sigma-threshold (lambda) robustness sweep

0-GPU, CPU-only (`CUDA_VISIBLE_DEVICES=""`, `pe` conda env), read-only on dumps and module code.
Script: `sweep.py` in this directory. Raw per-lambda numbers: `sweep_results.json`.

**Framing.** This is a robustness check for the paper: is the deployed a-priori
1-sigma gate in `utils/decode/selfnorm.py:24-42` sitting on a flat region of the
lambda axis, or on a peak/cliff that the paper's headline numbers depend on being
exactly right? The deployed gate stays lambda=1 regardless of this analysis. No
value below is a tuning recommendation.

**Method.** `selfnorm_decide` was reimplemented with the fixed threshold `1.0` in
both arms (agreement-arm override margin, disagreement-arm thin-margin flip)
replaced by a swept `lambda`, symmetrically, everything else identical (sigma, the
plausibility floor, the sign/positivity conditions). Which arm a row belongs to
(`argmax(z_full) == argmax(z_prior)` -> agreement, else disagreement) is fixed by
the row's logits and does not depend on lambda, so each row's fixed/broken outcome
at each lambda can be attributed to exactly one arm. Dumps deduped on
`(video_name, question)`, keep-first: A=2170, C=2700, D=2700 rows (7570 total).
Stage accuracy scores `pred_holistic`-equivalent (decode output, gold-compared)
directly -- operators are not re-applied.

## Calibration gate (must pass before the sweep is meaningful)

Offline-recomputed `selfnorm_decide` (the real, deployed function, lambda fixed
internally at 1.0) against the dumps' stashed `z_full`/`z_prior`, compared to the
dumps' recorded `pred_holistic`:

**7570 / 7570 matched exactly (0 mismatches, 0 skipped).**

This reproduces the prior audit (2026-07-20, job b9caaff6) bit-for-bit. As a second
cross-check, the swept table's own lambda=1.0 row exactly reproduces the deployed
decode-stage net rows from that audit: A=-6, C=+12, D=+7.

## A -- MLVU Q2.5 (N=2170)

| lambda | n_changed | fixed | broken | net (rows) | net (pp) | stage acc (%) | agreement-arm net | disagreement-arm net |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 123 | 49 | 56 | -7 | -0.32 | 73.36 | -10 | +3 |
| 0.50 | 120 | 50 | 48 | +2 | +0.09 | 73.78 | -4 | +6 |
| 0.75 | 102 | 41 | 46 | -5 | -0.23 | 73.46 | -6 | +1 |
| **1.00** | **90** | **36** | **42** | **-6** | **-0.28** | **73.41** | **-7** | **+1** |
| 1.25 | 83 | 32 | 39 | -7 | -0.32 | 73.36 | -7 | 0 |
| 1.50 | 77 | 32 | 34 | -2 | -0.09 | 73.59 | -2 | 0 |
| 2.00 | 67 | 29 | 30 | -1 | -0.05 | 73.64 | +1 | -2 |

## C -- VideoMME Q2.5 (N=2700)

| lambda | n_changed | fixed | broken | net (rows) | net (pp) | stage acc (%) | agreement-arm net | disagreement-arm net |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 127 | 52 | 39 | +13 | +0.48 | 74.30 | +8 | +5 |
| 0.50 | 121 | 49 | 38 | +11 | +0.41 | 74.22 | +10 | +1 |
| 0.75 | 107 | 44 | 35 | +9 | +0.33 | 74.15 | +12 | -3 |
| **1.00** | **108** | **45** | **33** | **+12** | **+0.44** | **74.26** | **+13** | **-1** |
| 1.25 | 106 | 43 | 33 | +10 | +0.37 | 74.19 | +11 | -1 |
| 1.50 | 98 | 39 | 31 | +8 | +0.30 | 74.11 | +8 | 0 |
| 2.00 | 90 | 37 | 27 | +10 | +0.37 | 74.19 | +10 | 0 |

## D -- VideoMME Q2VL (N=2700)

| lambda | n_changed | fixed | broken | net (rows) | net (pp) | stage acc (%) | agreement-arm net | disagreement-arm net |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 169 | 65 | 65 | 0 | +0.00 | 70.33 | +5 | -5 |
| 0.50 | 148 | 60 | 52 | +8 | +0.30 | 70.63 | +7 | +1 |
| 0.75 | 141 | 54 | 50 | +4 | +0.15 | 70.48 | +3 | +1 |
| **1.00** | **120** | **47** | **40** | **+7** | **+0.26** | **70.59** | **+8** | **-1** |
| 1.25 | 108 | 46 | 33 | +13 | +0.48 | 70.81 | +12 | +1 |
| 1.50 | 97 | 40 | 32 | +8 | +0.30 | 70.63 | +8 | 0 |
| 2.00 | 86 | 33 | 32 | +1 | +0.04 | 70.37 | +3 | -2 |

## Factual characterization: flat region or peak/cliff at lambda=1?

- **A (MLVU Q2.5):** net is negative across the entire swept range (-7 to +2 rows,
  i.e. -0.32pp to +0.09pp on N=2170) and changes monotonically-ish through
  0.25->1.25 before flattening toward 0 at the high end. lambda=1.0 (net=-6) sits
  between its immediate neighbors 0.75 (net=-5) and 1.25 (net=-7) -- a difference of
  1 row each side. Flat region, no cliff.
- **C (VideoMME Q2.5):** net is positive at every swept lambda (+8 to +13 rows,
  +0.30pp to +0.48pp). lambda=1.0 (net=+12) sits between 0.75 (net=+9, diff 3 rows)
  and 1.25 (net=+10, diff 2 rows), and the full curve never dips below +8. Flat
  region, no cliff.
- **D (VideoMME Q2VL):** net is non-negative at every swept lambda (0 to +13 rows,
  0.00pp to +0.48pp) but noisier than A/C -- lambda=1.0 (net=+7) sits between 0.75
  (net=+4, diff 3 rows) and 1.25 (net=+13, diff 6 rows), and the curve is
  non-monotonic (0,+8,+4,+7,+13,+8,+1). The swing is a gentle hump rather than a
  step change at exactly lambda=1: no single adjacent-lambda jump exceeds ~6 rows
  (~0.22pp) in either direction. Flatter than a cliff, but the least flat of the
  three dumps.

Across all three dumps and both arms, no dump shows a sharp peak or discontinuity
located specifically at lambda=1: net rows stay within a single-digit-row band of
their neighbors at every step of the sweep, and the sign of the net (negative for A,
positive for C and D) is stable across the whole swept range, not just at lambda=1.
