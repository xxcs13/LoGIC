# VideoMME counting-type question mass and deployed-stack accuracy

0-GPU full-pool dump analysis. Classification by QUESTION TEXT (and, for the
numeric-options subset, candidate TEXT) only -- never by answer/pred/correctness.

## Load: qwen25vl
- path: `/share/LoGIC/eval/exp/videomme_own_baseline_qwen25vl_2026-07-18/qwenvl25_7b/videomme/output.json`
- N before dedup: 2700
- N after dedup on (video_name, question): 2700

## Load: qwen2vl
- path: `/share/LoGIC/eval/exp/videomme_own_baseline_qwen2vl_2026-07-18/qwenvl2_7b/videomme/output.json`
- N before dedup: 2700
- N after dedup on (video_name, question): 2700

## Cross-backbone row-set identity check
- qwen25vl unique (video,question) keys: 2700
- qwen2vl unique (video,question) keys: 2700
- identical sets: True

## 1. Counting-type question mass

- Counting-type rows (qwen25vl dump): 287 / 2700 (10.63%)
- Counting-type rows (qwen2vl dump): 287 / 2700 (10.63%)
- Identical counting-row sets across backbones: True

### By task_type (short/medium/long), qwen25vl dump

| task_type | N total | N counting | % counting |
|---|---|---|---|
| short | 900 | 129 | 14.33% |
| medium | 900 | 101 | 11.22% |
| long | 900 | 57 | 6.33% |

### By task_type, qwen2vl dump (should match)

| task_type | N total | N counting | % counting |
|---|---|---|---|
| short | 900 | 129 | 14.33% |
| medium | 900 | 101 | 11.22% |
| long | 900 | 57 | 6.33% |

### Numeric-options-predominant subset (candidates are predominantly bare numerals)

Reported separately since this classification uses candidate OPTION text, not the
question text and not the answer.

- qwen25vl: 293 rows with predominantly-numeric options (10.85%)
- qwen2vl: 293 rows with predominantly-numeric options (10.85%)
- of qwen25vl numeric-options rows: 267 overlap with counting-type questions, 26 do not (numeric options but question text didn't match counting patterns -- e.g. duration/measurement questions)

## 2. Accuracy by stage: counting vs non-counting rows

### qwen25vl

| subset | N | pred_base acc | pred_holistic acc | pred (final) acc |
|---|---|---|---|---|
| counting | 287 | 150/287 = 52.26% | 146/287 = 50.87% | 146/287 = 50.87% |
| non-counting | 2413 | 1843/2413 = 76.38% | 1859/2413 = 77.04% | 1863/2413 = 77.21% |

### qwen2vl

| subset | N | pred_base acc | pred_holistic acc | pred (final) acc |
|---|---|---|---|---|
| counting | 287 | 140/287 = 48.78% | 139/287 = 48.43% | 139/287 = 48.43% |
| non-counting | 2413 | 1759/2413 = 72.90% | 1767/2413 = 73.23% | 1771/2413 = 73.39% |

## 3. Counting rows wrong at final pred (diagnostic mass only)

- N counting rows: 287 (matched across backbones: 287)
- wrong on qwen25vl: 141 / 287 (49.13%)
- wrong on qwen2vl: 148 / 287 (51.57%)
- wrong on BOTH: 109 / 287 (37.98%)

## 4. Sub-split: recurrence (event) counting vs static (object) counting

Heuristic: `recurrence` if question matches /how many times|how often|number of times/i;
`static` if it matches /how many|number of/ without "times"; else `other_counting`
(e.g. "how often" already captured by recurrence; catch-all for edge phrasing).

### qwen25vl: sub-split distribution

| sub-split | N | pred_base acc | pred_holistic acc | pred (final) acc |
|---|---|---|---|---|
| recurrence | 30 | 53.33% | 53.33% | 53.33% |
| static | 257 | 52.14% | 50.58% | 50.58% |
| other_counting | 0 | - | - | - |

### qwen2vl: sub-split distribution

| sub-split | N | pred_base acc | pred_holistic acc | pred (final) acc |
|---|---|---|---|---|
| recurrence | 30 | 43.33% | 43.33% | 43.33% |
| static | 257 | 49.42% | 49.03% | 49.03% |
| other_counting | 0 | - | - | - |

### 10 example questions: recurrence sub-split

- How many times does the interviewed girl appear in the video?
- How many times do the two people in the video give different answers to the question?
- How many times does the sport of skipping appear in the video?
- How many times are rocket part separations shown in the video?
- How many times does the play die?
- How many times has LOUISVILLE been ahead in the video?
- According to the video, the price at which Jonas and Max sell drugs is approximately how many times the price in the origin country, Colombia?
- How often do the people in the video take water breaks per workout?
- How many times is the sun visible in the video?
- How many times does the instructor in the video appear in different scenarios?

### 10 example questions: static sub-split

- According to the video, how many individuals were in the car when Archduke Franz Ferdinand was assassinated?
- Based on the information provided by the video, what is the maximum number of fingers required to play this piece of music?
- How many kinds of chords are played in the video?
- How many red flags appear in the video?
- How many adult men, aged 18 years or older, can be seen in the video?
- How many areas are divided into the video?
- Which of the following options correctly states the number of people visible in the video?
- How many changes in the development of mobile phones are introduced in the video?
- What is the number of three-dimensional graphics that can be seen in this video?
- How many streams did the cat cross in the video?

## 5. Numeric spans in candidate options, recurrence subset

- N recurrence rows: 30; N numeric option-tokens extracted: 119
- min: 0.0, max: 3800.0, median: 4.0, mean: 67.98

| bucket | N option-tokens |
|---|---|
| 0-5 | 83 |
| 6-10 | 25 |
| 11-20 | 1 |
| 21-50 | 2 |
| 50+ | 8 |

- Of 30 recurrence rows, 29 (96.67%) have predominantly bare-numeral options.

### Heuristic caveat (manual sanity-check)

Manually inspecting all 30 recurrence-subset questions: 2/30 are false positives for
"event recurrence" -- they match `how many times` literally but are ratio/multiplier
questions, not event counts:
- "According to the video, the price at which Jonas and Max sell drugs is approximately
  how many times the price in the origin country, Colombia?" (options: 2, 33, 10, 333)
- "According to the video, guess how many times more powerful is the PS5 than the PS2?"
  (options: 2800, 3800, 380, 80 -- source of the 3800 max in the numeric-span table above)

These 2 rows account for the two largest numeric-span outliers (2800/3800/380 range) in
section 5. Excluding them, the remaining 28/30 recurrence rows are genuine event-recurrence
counting with small-integer options (see bucket table: 83/119 option-tokens are in 0-5,
108/119 are <=10 once these 2 rows' 8 large-value tokens are excluded).

