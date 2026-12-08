# Ordering decomposition A/B — full MLVU accuracy

| model | arm | order subset | full MLVU | accuracy | vs current |
|---|---|---|---|---|---|
| Qwen2.5-VL | current deployed | 222/259 | 1679/2174 | 77.23% | — |
| Qwen2.5-VL | A · regex parser (re-run) | 221/259 | 1678/2174 | 77.18% | -0.05pp |
| **Qwen2.5-VL** | **B · VLM events + code orderings** | **217/259** | **1674/2174** | **77.00%** | **-0.23pp** |
| Qwen2-VL | current deployed | 209/259 | 1657/2174 | 76.22% | — |
| Qwen2-VL | A · regex parser (re-run) | 211/259 | 1659/2174 | 76.31% | +0.09pp |
| **Qwen2-VL** | **B · VLM events + code orderings** | **210/259** | **1658/2174** | **76.26%** | **+0.05pp** |

## Qwen2.5-VL
- **B − A = -4 rows** on the order subset = **-0.18pp** of full MLVU
- McNemar A>B 5, B>A 1, two-sided exact p = 0.2188
- event_order overrides: A 16, B 16
- arm A reproduces the deployed dump on 257/259 rows  ← **not a clean reproduction**

### 6 rows where the arms differ

| video | gold | A holistic | A | B holistic | B | who gains |
|---|---|---|---|---|---|---|
| order_110.mp4 | C | C | C | C | A | A |
| order_171.mp4 | B | B | B | B | C | A |
| order_270.mp4 | B | D | B | D | D | A |
| order_284.mp4 | B | D | B | D | D | A |
| order_289.mp4 | D | A | D | A | A | A |
| order_338.mp4 | B | D | D | B | B | B |


## Qwen2-VL
- **B − A = -1 rows** on the order subset = **-0.05pp** of full MLVU
- McNemar A>B 1, B>A 0, two-sided exact p = 1.0000
- event_order overrides: A 49, B 47
- arm A reproduces the deployed dump on 257/259 rows  ← **not a clean reproduction**

### 2 rows where the arms differ

| video | gold | A holistic | A | B holistic | B | who gains |
|---|---|---|---|---|---|---|
| order_27.mp4 | A | B | B | B | D | neither |
| order_289.mp4 | D | B | D | B | B | A |

