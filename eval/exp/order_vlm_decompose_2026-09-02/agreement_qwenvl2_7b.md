# VLM decomposition vs regex parser — `raw_qwenvl2_7b.json`


## mlvu

**Rows the parser fires on today: 259**

| verdict | rows | share |
|---|---|---|
| equivalent | 131 | 50.6% |
| order_differs | 111 | 42.9% |
| vlm_refused | 16 | 6.2% |
| not_permutation | 1 | 0.4% |

Event-text alignment (min pairwise Jaccard): median 1.00, p10 1.00, zero-overlap rows 0

## videomme

**Rows the parser fires on today: 89**

| verdict | rows | share |
|---|---|---|
| equivalent | 48 | 53.9% |
| order_differs | 36 | 40.4% |
| size_mismatch | 4 | 4.5% |
| unresolved_text | 1 | 1.1% |

Event-text alignment (min pairwise Jaccard): median 1.00, p10 1.00, zero-overlap rows 0

**Rows the parser does not fire on: 55**

| verdict | rows |
|---|---|
| new_fire | 10 |
| new_fire_invalid | 25 |
| both_abstain | 20 |
