# M1a: query-term-type survival under deployed chance-null PE filter

0-GPU, CPU-only, read-only audit. Gold (`answer`) used only in section 3's aggregate accuracy-context table -- never to classify/filter rows or terms.

Dumps: dedup `(video_name, question)` keep-first.


## A_MLVU_Q2.5

- total rows (post-dedup): 2170
- PE-active rows (pe_diag != null): 2127
- reconstruction-inconsistent rows (excluded from all tables below): 1379

  Diagnostic context (descriptive only, not used to exclude/include): 1379/1379 inconsistent rows have duration (frame count) < this deploy's --pe_min_frames=900 routing threshold, vs 599/748 of the reconstruction-consistent rows. All inconsistent rows sit below the threshold, consistent with these rows' pe_diag having been carried over from a different PE-routing configuration than the current script's `--pe_min_frames 900` (e.g. checkpoint resume across configs) -- their exact runtime qterms cannot be reconstructed from `info.keywords`, hence exclusion.

  Inconsistent rows (len(qterms) vs max(kept+dropped)) -- first 20:

  | video_name | question (trunc) | len(qterms) | max_idx | idx_union_size | duration |
  |---|---|---|---|---|---|
  | ego_51.mp4 | Where was the oven turntable plate before I picked | 8 | 4 | 5 | 480 |
  | ego_22.mp4 | How many square frames hung on the wall opposite t | 8 | 4 | 5 | 480 |
  | ego_3.mp4 | Who did I interact with when I was holding the ora | 6 | 4 | 5 | 418 |
  | ego_69.mp4 | Where was the red plastic shopping basket before s | 6 | 4 | 5 | 480 |
  | ego_3.mp4 | How many ties were kept on the display table? | 6 | 4 | 5 | 418 |
  | ego_63.mp4 | Did I leave the room door open? | 6 | 4 | 5 | 448 |
  | ego_43.mp4 | Did I leave the door open ? | 6 | 4 | 5 | 480 |
  | ego_55.mp4 | How many white buckets were there in the truck? | 6 | 4 | 5 | 480 |
  | ego_42.mp4 | Whom did I talk to at the store? | 6 | 4 | 5 | 480 |
  | ego_25.mp4 | What word was written on the black bag? | 6 | 4 | 5 | 480 |
  | ego_25.mp4 | How many trash cans did I see on the front porch o | 7 | 4 | 5 | 480 |
  | ego_17.mp4 | Did I cut the wood plank? | 6 | 4 | 5 | 480 |
  | ego_16.mp4 | Where was the water bottle? | 5 | 5 | 6 | 480 |
  | ego_15.mp4 | Where did I put the big glass cup ? | 5 | 5 | 6 | 480 |
  | ego_63.mp4 | Where did I put the trashcan? | 5 | 5 | 6 | 448 |
  | ego_43.mp4 | What did I wear on my hands? | 5 | 5 | 6 | 480 |
  | ego_29.mp4 | How many bolts did I unscrew from the back case of | 7 | 5 | 6 | 428 |
  | ego_80.mp4 | Did the lady plug the coffee machine? | 7 | 5 | 6 | 480 |
  | ego_40.mp4 | What color of shoes was the man wearing as he cros | 5 | 5 | 6 | 480 |
  | ego_62.mp4 | Where did I put the book? | 5 | 5 | 6 | 480 |
- rows used in analysis below: 748

### 1. Survival rate per term class (overall)

| term class | kept/total | survival |
|---|---|---|
| KEYWORD | 743/1194 | 62.2% |
| OPTION-numeric | 10/723 | 1.4% |
| OPTION-short | 984/1571 | 62.6% |
| OPTION-long | 519/698 | 74.4% |

### 1b. Survival rate per term class, by group (task_type for A / duration bucket for C)


**group = anomaly_reco**

| term class | kept/total | survival |
|---|---|---|
| KEYWORD | 4/152 | 2.6% |
| OPTION-short | 275/388 | 70.9% |

**group = count**

| term class | kept/total | survival |
|---|---|---|
| KEYWORD | 163/163 | 100.0% |
| OPTION-numeric | 0/652 | 0.0% |

**group = ego**

| term class | kept/total | survival |
|---|---|---|
| KEYWORD | 225/274 | 82.1% |
| OPTION-numeric | 10/71 | 14.1% |
| OPTION-short | 153/254 | 60.2% |
| OPTION-long | 293/391 | 74.9% |

**group = findNeedle**

| term class | kept/total | survival |
|---|---|---|
| KEYWORD | 219/262 | 83.6% |
| OPTION-short | 194/261 | 74.3% |
| OPTION-long | 131/167 | 78.4% |

**group = order**

| term class | kept/total | survival |
|---|---|---|
| KEYWORD | 131/157 | 83.4% |
| OPTION-short | 12/76 | 15.8% |
| OPTION-long | 44/44 | 100.0% |

**group = topic_reasoning**

| term class | kept/total | survival |
|---|---|---|
| KEYWORD | 1/186 | 0.5% |
| OPTION-short | 350/592 | 59.1% |
| OPTION-long | 51/96 | 53.1% |

### 2. Per-row kept-composition

| composition | rows | fraction |
|---|---|---|
| options-only | 269 | 36.0% |
| keywords-only | 234 | 31.3% |
| mixed | 245 | 32.8% |
| empty | 0 | 0.0% |

Rows with kept==1 (single surviving term): 187 (25.0% of analyzed rows)

kept==1 rows' surviving-term class distribution:

| class of the sole kept term | rows | fraction of kept==1 rows |
|---|---|---|
| KEYWORD | 177 | 94.7% |
| QUESTION-FALLBACK | 0 | 0.0% |
| OPTION | 10 | 5.3% |

### 3. Aggregate accuracy context by kept-composition class (descriptive only)

| composition | n | pred==answer | accuracy |
|---|---|---|---|
| options-only | 269 | 213 | 79.2% |
| keywords-only | 234 | 179 | 76.5% |
| mixed | 245 | 183 | 74.7% |
| empty | 0 | 0 | n/a |

### 4. OPTION-numeric survival: count/how-many rows vs overall

- OPTION-numeric survival, all rows: 10/723 (1.4%)
- OPTION-numeric survival, task_type=='count' rows: 0/652 (0.0%)
- OPTION-numeric survival, question contains 'how many': 10/535 (1.9%)

## C_VMME_Q2.5

- total rows (post-dedup): 2700
- PE-active rows (pe_diag != null): 912
- reconstruction-inconsistent rows (excluded from all tables below): 0
- rows used in analysis below: 912

### 1. Survival rate per term class (overall)

| term class | kept/total | survival |
|---|---|---|
| KEYWORD | 2037/2601 | 78.3% |
| OPTION-numeric | 36/191 | 18.8% |
| OPTION-short | 539/770 | 70.0% |
| OPTION-long | 2349/2687 | 87.4% |

### 1b. Survival rate per term class, by group (task_type for A / duration bucket for C)


**group = long**

| term class | kept/total | survival |
|---|---|---|
| KEYWORD | 2010/2573 | 78.1% |
| OPTION-numeric | 32/187 | 17.1% |
| OPTION-short | 522/753 | 69.3% |
| OPTION-long | 2322/2660 | 87.3% |

**group = medium**

| term class | kept/total | survival |
|---|---|---|
| KEYWORD | 27/28 | 96.4% |
| OPTION-numeric | 4/4 | 100.0% |
| OPTION-short | 17/17 | 100.0% |
| OPTION-long | 27/27 | 100.0% |

### 2. Per-row kept-composition

| composition | rows | fraction |
|---|---|---|
| options-only | 75 | 8.2% |
| keywords-only | 75 | 8.2% |
| mixed | 762 | 83.6% |
| empty | 0 | 0.0% |

Rows with kept==1 (single surviving term): 38 (4.2% of analyzed rows)

kept==1 rows' surviving-term class distribution:

| class of the sole kept term | rows | fraction of kept==1 rows |
|---|---|---|
| KEYWORD | 31 | 81.6% |
| QUESTION-FALLBACK | 0 | 0.0% |
| OPTION | 7 | 18.4% |

### 3. Aggregate accuracy context by kept-composition class (descriptive only)

| composition | n | pred==answer | accuracy |
|---|---|---|---|
| options-only | 75 | 56 | 74.7% |
| keywords-only | 75 | 41 | 54.7% |
| mixed | 762 | 542 | 71.1% |
| empty | 0 | 0 | n/a |

### 4. OPTION-numeric survival: count/how-many rows vs overall

- OPTION-numeric survival, all rows: 36/191 (18.8%)
- OPTION-numeric survival, task_type=='count' rows: 0/0 (n/a)
- OPTION-numeric survival, question contains 'how many': 31/183 (16.9%)

## Factual summary

Across 748 PE-active MLVU rows and 912 PE-active VideoMME rows (post-dedup, reconstruction-consistent), KEYWORD terms survive the chance-null filter at 62.2% (MLVU) vs 78.3% (VideoMME), while OPTION-numeric terms survive far less often overall (1.4% MLVU, 18.8% VideoMME). On MLVU count-task_type rows specifically, OPTION-numeric survival is 0.0% (0/652), consistent with the previously measured structural finding that numeric option terms essentially never beat the null on counting questions. On VideoMME rows whose question contains "how many", OPTION-numeric survival is 16.9% (31/183), which does not show the same near-zero pattern as MLVU. Kept-row composition differs sharply by benchmark: MLVU splits roughly evenly across options-only/keywords-only/mixed (36.0%/31.3%/32.8%), while VideoMME is dominated by mixed rows (83.6%), yet on both dumps kept==1 rows (the sole surviving term) are dominated by a KEYWORD term (94.7% MLVU, 81.6% VideoMME), and keyword survival on MLVU is strongly task_type-dependent -- near-zero on topic_reasoning (0.5%) and anomaly_reco (2.6%) vs 80%+ on ego/findNeedle/order/count -- a spread not present in VideoMME's duration-bucket breakdown, which has no PE-active 'short' rows at all (PE only routes long videos past pe_min_frames) and shows KEYWORD survival in the high-70s (long) to high-90s (medium, n=28) for the two buckets that do have PE-active rows.


Caveat: 1379/2127 MLVU PE-active rows (64.8%) were excluded for reconstruction-inconsistency (qterms could not be matched to pe_diag's index space), concentrated below the deploy's pe_min_frames=900 routing threshold -- likely mixed checkpoint provenance; the MLVU tables above reflect only the 748 consistent rows. VideoMME had zero such exclusions (912/912 rows all consistent).
