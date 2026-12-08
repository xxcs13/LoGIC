# VLM decomposition vs regex parser — `raw_qwenvl25_7b.json`


## mlvu

**Rows the parser fires on today: 259**

| verdict | rows | share |
|---|---|---|
| equivalent | 219 | 84.6% |
| order_differs | 26 | 10.0% |
| vlm_refused | 10 | 3.9% |
| unresolved_text | 4 | 1.5% |

Event-text alignment (min pairwise Jaccard): median 1.00, p10 1.00, zero-overlap rows 0

## videomme

**Rows the parser fires on today: 89**

| verdict | rows | share |
|---|---|---|
| equivalent | 73 | 82.0% |
| order_differs | 11 | 12.4% |
| size_mismatch | 3 | 3.4% |
| vlm_refused | 1 | 1.1% |
| unresolved_text | 1 | 1.1% |

Event-text alignment (min pairwise Jaccard): median 1.00, p10 1.00, zero-overlap rows 0

**Rows the parser does not fire on: 55**

| verdict | rows |
|---|---|
| new_fire | 6 |
| new_fire_invalid | 22 |
| both_abstain | 27 |
