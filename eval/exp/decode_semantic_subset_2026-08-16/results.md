# Module II semantic decision subset diagnostics

This analysis uses saved deployment logits only. It does not run a model and does not use a GPU.

The shared row scope retains rows with both decoder logit vectors and excludes questions whose question and options activate either supported temporal structure. Event ordering uses `parse_order`. Recurrence uses `is_recurrence_count` together with numeric options.

## Scope validation

| Benchmark | Qwen2.5 VL | Qwen2 VL | Row identities match |
|---|---:|---:|---|
| VideoMME | 2583 | 2583 | yes |
| MLVU | 1709 | 1709 | yes |
| LVB | 1320 | 1320 | yes |

## Component diagnostic

| Cell | Full context | Contrast | Plausibility | Normalized margin | Complete |
|---|---:|---:|---:|---:|---:|
| VideoMME Qwen2.5 VL | 74.33 | 71.97 | 74.37 | 74.45 | 74.80 |
| VideoMME Qwen2 VL | 71.35 | 67.25 | 71.51 | 70.93 | 71.78 |
| MLVU Qwen2.5 VL | 75.78 | 69.63 | 75.07 | 74.66 | 75.83 |
| MLVU Qwen2 VL | 75.72 | 71.09 | 75.42 | 74.31 | 75.54 |
| LVB Qwen2.5 VL | 63.86 | 54.92 | 61.97 | 60.91 | 62.80 |
| LVB Qwen2 VL | 59.47 | 48.64 | 59.02 | 57.65 | 59.70 |
| VideoMME LLaVA Video | 71.27 | 67.17 | 71.43 | 71.04 | 71.78 |
| MLVU LLaVA Video | 75.54 | 69.51 | 75.42 | 74.84 | 75.83 |
| LVB LLaVA Video | 61.06 | 48.03 | 60.91 | 56.44 | 60.38 |

## Decision case diagnostic

| Benchmark | Host | Agreement | Disagreement | Both |
|---|---|---:|---:|---:|
| VideoMME | Qwen2.5 VL | 74.72 | 74.41 | 74.80 |
| VideoMME | Qwen2 VL | 71.58 | 71.54 | 71.78 |
| MLVU | Qwen2.5 VL | 75.37 | 76.24 | 75.83 |
| MLVU | Qwen2 VL | 75.31 | 75.95 | 75.54 |
| LVB | Qwen2.5 VL | 63.26 | 63.41 | 62.80 |
| LVB | Qwen2 VL | 60.08 | 59.09 | 59.70 |

For all four VideoMME and MLVU cells, Complete and Both are identical before rounding. The complete rule is best or tied after rounding in three of the four primary cells. On MLVU with Qwen2 VL, full context is 75.72 and the complete rule is 75.54.

