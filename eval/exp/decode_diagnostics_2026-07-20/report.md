# Decode diagnostics + log-space variant triage  (2026-07-20, CPU-only)

## Calibration gate (offline selfnorm @ lambda=1 must reproduce pred_holistic)

| dump | rows | matched pred_holistic |
|------|-----:|----------------------:|
| A MLVU Q2.5 | 2170 | 2170/2170 |
| C VMME Q2.5 | 2700 | 2700/2700 |
| D VMME Q2VL | 2700 | 2700/2700 |
| **TOTAL** | **7570** | **7570/7570** |

## Part 1 — diagnostics

### 1a. Cross-pass scale  (std z_full vs std z_prior; mean shift; std correlation)

| dump | med std(zf) [Q1,Q3] | med std(zp) [Q1,Q3] | med mean(zf)-mean(zp) [Q1,Q3] | corr(std_zf,std_zp) |
|------|--------------------|--------------------|-------------------------------|---------------------|
| A | 2.23 [1.59,2.93] | 0.89 [0.58,1.37] | +1.88 [+0.50,+3.73] | +0.331 |
| C | 2.62 [1.62,3.53] | 0.98 [0.58,1.56] | +0.22 [-0.44,+1.12] | +0.317 |
| D | 1.76 [1.08,2.54] | 0.82 [0.53,1.25] | -0.25 [-0.53,+0.03] | +0.372 |

### 1b. e-offset  (per-row mean(e)=mean(z_full - z_prior) distribution)

| dump | med mean(e) [Q1,Q3] | share mean(e)>0 |
|------|--------------------|-----------------|
| A | +1.875 [+0.500,+3.730] | 83.3% |
| C | +0.219 [-0.438,+1.125] | 58.6% |
| D | -0.250 [-0.531,+0.031] | 25.1% |
Note: mean(e) is mathematically mean(zf)-mean(zp); reported as the video-contribution offset.

### 1c. Changed-row firing-statistic concentration (deployed selfnorm)

agree fire stat=(e_c-e_base)/sigma (>1 fires); disagree fire stat=(z1-z2)/sigma (<1 fires).

| dump | arm | #fires | knife-edge [1.00,1.25] | share | [0.75,1.00) |
|------|-----|-------:|----------------------:|------:|------------:|
| A | agree | 46 | 8 | 17% | 0 |
| A | disagree | 44 | 0 | 0% | 4 |
| C | agree | 55 | 7 | 13% | 0 |
| C | disagree | 53 | 0 | 0% | 7 |
| D | agree | 71 | 19 | 27% | 0 |
| D | disagree | 49 | 0 | 0% | 7 |

### 1d. Fidelity-mismatch (argmax(z_full) != pred_base)  x  decode-changed overlap

| dump | #mismatch | #decode-changed | overlap | overlap fixed | overlap broken |
|------|----------:|----------------:|--------:|--------------:|---------------:|
| A | 31 | 90 | 0 | 0 | 0 |
| C | 26 | 108 | 0 | 0 | 0 |
| D | 69 | 120 | 1 | 0 | 1 |

### 1e. Agreement-arm autopsy — A (MLVU, negative cell) — deployed selfnorm agree fires

- agree-arm fires: 46  (fixed 17 / broken 24 / wrong->wrong 5)
- gold in plausible set at fire time: 41/46
- break pattern: flipped AWAY from a correct base = 24; base already wrong, moved to another wrong video-endorsed option = 5

## Part 2 — log-space variant triage

Metrics: decode stage only (new letter vs pred_base); operators NOT re-applied.

| variant | dump | n_changed | fixed | broken | net |
|---------|------|----------:|------:|-------:|----:|
| selfnorm (deployed) | A MLVU Q2.5 | 90 | 36 | 42 | -6 |
| selfnorm (deployed) | C VMME Q2.5 | 108 | 45 | 33 | +12 |
| selfnorm (deployed) | D VMME Q2VL | 120 | 47 | 40 | +7 |
| LS (sigma=std log_softmax zf) | A MLVU Q2.5 | 91 | 36 | 43 | -7 |
| LS (sigma=std log_softmax zf) | C VMME Q2.5 | 111 | 48 | 33 | +15 |
| LS (sigma=std log_softmax zf) | D VMME Q2VL | 122 | 47 | 40 | +7 |
| LS-sigma_e (sigma=std e') | A MLVU Q2.5 | 108 | 42 | 51 | -9 |
| LS-sigma_e (sigma=std e') | C VMME Q2.5 | 132 | 54 | 44 | +10 |
| LS-sigma_e (sigma=std e') | D VMME Q2VL | 171 | 67 | 63 | +4 |

### Paired disagreement: LS (sigma=std log_softmax zf)  vs  selfnorm (deployed)

| dump | rows differ | var correct | selfnorm correct | both wrong (diff letters) |
|------|------------:|------------:|-----------------:|--------------------------:|
| A MLVU Q2.5 | 1 | 0 | 1 | 0 |
| C VMME Q2.5 | 3 | 3 | 0 | 0 |
| D VMME Q2VL | 2 | 0 | 0 | 2 |

### Paired disagreement: LS-sigma_e (sigma=std e')  vs  selfnorm (deployed)

| dump | rows differ | var correct | selfnorm correct | both wrong (diff letters) |
|------|------------:|------------:|-----------------:|--------------------------:|
| A MLVU Q2.5 | 18 | 6 | 9 | 3 |
| C VMME Q2.5 | 26 | 10 | 12 | 4 |
| D VMME Q2VL | 57 | 21 | 24 | 12 |

## Part 2 — Verdicts vs pre-registered bar

- **LS (sigma=std log_softmax zf)**: net A=-7 (sn -6), C=+15 (sn +12), D=+7 (sn +7) -> FAILS triage
- **LS-sigma_e (sigma=std e')**: net A=-9 (sn -6), C=+10 (sn +12), D=+4 (sn +7) -> FAILS triage

