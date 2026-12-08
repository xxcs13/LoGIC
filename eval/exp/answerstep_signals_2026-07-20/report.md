# answerstep_signals -- 0-GPU dump analysis (2026-07-20)

CPU-only, read-only on dumps. Dedup key: (video_name, question), keep-first.

Gold used only for aggregate accuracy tables in Part 1(d)/(e) and Part 2(b) -- no per-row gold mining, no design proposals.


# PART 1 -- language-prior position bias


## Part 1 -- MLVU Q2.5 (dump A), n=2170

(a)/(b) Letter distributions -- count (%) -- argmax(z_prior), argmax(z_full), pred_base vs gold:

| source | A | B | C | D | n |
|---|---|---|---|---|---|
| gold answer | 542 (25.0%) | 544 (25.1%) | 543 (25.0%) | 541 (24.9%) | 2170 |
| argmax(z_prior) | 429 (19.8%) | 629 (29.0%) | 510 (23.5%) | 602 (27.7%) | 2170 |
| argmax(z_full) | 546 (25.2%) | 572 (26.4%) | 519 (23.9%) | 533 (24.6%) | 2170 |
| pred_base | 530 (24.4%) | 572 (26.4%) | 532 (24.5%) | 536 (24.7%) | 2170 |

Excess over gold (percentage points, argmax(z_prior) - gold):
| A | B | C | D |
|---|---|---|---|
|  -5.2 |  +3.9 |  -1.5 |  +2.8 |

(sanity) pred_base == argmax(z_full) agreement: 98.6% (n=2170)

(c) Mean z_prior per letter position (n=2170):

| A | B | C | D |
|---|---|---|---|
| 20.220 | 20.450 | 20.237 | 20.457 |

(d) pred_base accuracy conditional on prior agreement:

| group | n | pred_base acc |
|---|---|---|
| pred_base == argmax(z_prior) | 1055 | 76.6% |
| pred_base != argmax(z_prior) | 1115 | 70.9% |

(e) Per-group breakdown -- MLVU task_type:

| group | n | gold top letter | argmax(z_prior) top letter | excess (top, pp) | pred_base acc |
|---|---|---|---|---|---|
| plotQA | 539 | C (25.2%) | B (27.6%) | +2.8 | 75.5% |
| findNeedle | 355 | A (25.1%) | D (26.5%) | +1.7 | 82.0% |
| ego | 348 | D (25.3%) | D (25.9%) | +0.6 | 62.4% |
| topic_reasoning | 263 | B (26.2%) | B (39.2%) | +12.9 | 87.1% |
| order | 259 | A (25.1%) | C (32.8%) | +7.7 | 81.9% |
| count | 206 | A (25.2%) | B (43.7%) | +18.4 | 46.6% |
| anomaly_reco | 200 | D (26.0%) | C (29.5%) | +4.5 | 73.5% |

**Summary (MLVU Q2.5):** argmax(z_prior) concentrates on B (29.0%) vs gold's near-uniform B (25.1%), a +3.9pp excess that argmax(z_full)/pred_base largely inherit (agreement 98.6%). Mean z_prior is highest at position D (20.457 vs 20.220 lowest), confirming a positional (not content) skew in the frozen parametric prior. pred_base accuracy is 76.6% when it agrees with argmax(z_prior) vs 70.9% when it overrides the prior, i.e. rows where the model departs from its own positional prior are less accurate.


## Part 1 -- VMME Q2.5 (dump C), n=2700

(a)/(b) Letter distributions -- count (%) -- argmax(z_prior), argmax(z_full), pred_base vs gold:

| source | A | B | C | D | n |
|---|---|---|---|---|---|
| gold answer | 677 (25.1%) | 735 (27.2%) | 684 (25.3%) | 604 (22.4%) | 2700 |
| argmax(z_prior) | 462 (17.1%) | 803 (29.7%) | 666 (24.7%) | 769 (28.5%) | 2700 |
| argmax(z_full) | 649 (24.0%) | 715 (26.5%) | 677 (25.1%) | 659 (24.4%) | 2700 |
| pred_base | 636 (23.6%) | 709 (26.3%) | 688 (25.5%) | 667 (24.7%) | 2700 |

Excess over gold (percentage points, argmax(z_prior) - gold):
| A | B | C | D |
|---|---|---|---|
|  -8.0 |  +2.5 |  -0.7 |  +6.1 |

(sanity) pred_base == argmax(z_full) agreement: 99.0% (n=2700)

(c) Mean z_prior per letter position (n=2700):

| A | B | C | D |
|---|---|---|---|
| 23.235 | 23.576 | 23.327 | 23.465 |

(d) pred_base accuracy conditional on prior agreement:

| group | n | pred_base acc |
|---|---|---|
| pred_base == argmax(z_prior) | 1186 | 73.9% |
| pred_base != argmax(z_prior) | 1514 | 73.7% |

(e) Per-group breakdown -- VMME duration bucket (stored in task_type):

| group | n | gold top letter | argmax(z_prior) top letter | excess (top, pp) | pred_base acc |
|---|---|---|---|---|---|
| long | 900 | B (27.4%) | B (29.6%) | +2.1 | 68.9% |
| medium | 900 | A (26.1%) | B (28.7%) | +2.7 | 73.2% |
| short | 900 | B (28.2%) | B (31.0%) | +2.8 | 79.3% |

**Summary (VMME Q2.5):** argmax(z_prior) concentrates on B (29.7%) vs gold's near-uniform B (27.2%), a +2.5pp excess that argmax(z_full)/pred_base largely inherit (agreement 99.0%). Mean z_prior is highest at position B (23.576 vs 23.235 lowest), confirming a positional (not content) skew in the frozen parametric prior. pred_base accuracy is 73.9% when it agrees with argmax(z_prior) vs 73.7% when it overrides the prior, i.e. rows where the model departs from its own positional prior are less accurate.


## Part 1 -- VMME Q2VL (dump D), n=2700

(a)/(b) Letter distributions -- count (%) -- argmax(z_prior), argmax(z_full), pred_base vs gold:

| source | A | B | C | D | n |
|---|---|---|---|---|---|
| gold answer | 677 (25.1%) | 735 (27.2%) | 684 (25.3%) | 604 (22.4%) | 2700 |
| argmax(z_prior) | 599 (22.2%) | 752 (27.9%) | 710 (26.3%) | 639 (23.7%) | 2700 |
| argmax(z_full) | 646 (23.9%) | 752 (27.9%) | 719 (26.6%) | 583 (21.6%) | 2700 |
| pred_base | 610 (22.6%) | 744 (27.6%) | 733 (27.1%) | 613 (22.7%) | 2700 |

Excess over gold (percentage points, argmax(z_prior) - gold):
| A | B | C | D |
|---|---|---|---|
|  -2.9 |  +0.6 |  +1.0 |  +1.3 |

(sanity) pred_base == argmax(z_full) agreement: 97.4% (n=2700)

(c) Mean z_prior per letter position (n=2700):

| A | B | C | D |
|---|---|---|---|
| 20.109 | 20.198 | 20.115 | 20.036 |

(d) pred_base accuracy conditional on prior agreement:

| group | n | pred_base acc |
|---|---|---|
| pred_base == argmax(z_prior) | 1333 | 69.5% |
| pred_base != argmax(z_prior) | 1367 | 71.1% |

(e) Per-group breakdown -- VMME duration bucket (stored in task_type):

| group | n | gold top letter | argmax(z_prior) top letter | excess (top, pp) | pred_base acc |
|---|---|---|---|---|---|
| long | 900 | B (27.4%) | C (27.8%) | +2.0 | 64.6% |
| medium | 900 | A (26.1%) | B (29.3%) | +3.3 | 69.8% |
| short | 900 | B (28.2%) | B (28.3%) | +0.1 | 76.7% |

**Summary (VMME Q2VL):** argmax(z_prior) concentrates on B (27.9%) vs gold's near-uniform B (27.2%), a +0.6pp excess that argmax(z_full)/pred_base largely inherit (agreement 97.4%). Mean z_prior is highest at position B (20.198 vs 20.036 lowest), confirming a positional (not content) skew in the frozen parametric prior. pred_base accuracy is 69.5% when it agrees with argmax(z_prior) vs 71.1% when it overrides the prior, i.e. rows where the model departs from its own positional prior are more accurate.


# PART 2 -- router time-hint idle signal


## Part 2 -- MLVU Q2.5 (dump A), n=2170

(a) info['time'] value set observed: ['begin', 'begin, end', 'end', 'none']

Overall distribution:

| time value | n | % |
|---|---|---|
| begin | 1420 | 65.4% |
| none | 698 | 32.2% |
| end | 51 | 2.4% |
| begin, end | 1 | 0.0% |

By MLVU task_type:

| group | n | begin | none | end | begin, end |
|---|---|---|---|---|---|
| plotQA | 539 | 462 (86%) | 30 (6%) | 47 (9%) | 0 (0%) |
| findNeedle | 355 | 338 (95%) | 17 (5%) | 0 (0%) | 0 (0%) |
| ego | 348 | 238 (68%) | 108 (31%) | 2 (1%) | 0 (0%) |
| topic_reasoning | 263 | 93 (35%) | 170 (65%) | 0 (0%) | 0 (0%) |
| order | 259 | 256 (99%) | 0 (0%) | 2 (1%) | 1 (0%) |
| count | 206 | 0 (0%) | 206 (100%) | 0 (0%) | 0 (0%) |
| anomaly_reco | 200 | 33 (16%) | 167 (84%) | 0 (0%) | 0 (0%) |

(b) final-pred (`pred` vs `answer`) accuracy per time value:

| time value | n | acc |
|---|---|---|
| begin | 1420 | 77.8% |
| none | 698 | 76.4% |
| end | 51 | 80.4% |
| begin, end | 1 | 100.0% |

(d) Rows with time != 'none': 1472. Of those, PE-long-routed (pe_diag not null, i.e. frame selection could consume the hint): 1472 (100.0%).

For reference, total PE-long-routed rows in this dump: 2127 (98.0% of 2170); of those, 1472 (69.2%) also carry a non-'none' time hint.

**Summary (MLVU Q2.5):** info['time'] takes values ['begin', 'begin, end', 'end', 'none'], dominated by 'begin' (1420 rows, 65.4%) vs 'none' (698 rows, 32.2%). Final-pred accuracy on 'none' rows is 76.4% (n=698), comparable to 'begin' rows at 77.8%. Only 1472/1472 (100.0%) of time-hinted rows are PE-long-routed, i.e. the hint is idle (no consumer) on the remaining 0 rows.


## Part 2 -- VMME Q2.5 (dump C), n=2700

(a) info['time'] value set observed: ['begin', 'begin, end', 'beginning, end', 'end', 'latter part', 'middle', 'none']

Overall distribution:

| time value | n | % |
|---|---|---|
| begin | 2177 | 80.6% |
| none | 316 | 11.7% |
| end | 177 | 6.6% |
| middle | 20 | 0.7% |
| latter part | 5 | 0.2% |
| begin, end | 3 | 0.1% |
| beginning, end | 2 | 0.1% |

By VMME duration bucket:

| group | n | begin | none | end | middle | latter part | begin, end | beginning, end |
|---|---|---|---|---|---|---|---|---|
| long | 900 | 734 (82%) | 102 (11%) | 44 (5%) | 11 (1%) | 5 (1%) | 3 (0%) | 1 (0%) |
| medium | 900 | 746 (83%) | 77 (9%) | 70 (8%) | 7 (1%) | 0 (0%) | 0 (0%) | 0 (0%) |
| short | 900 | 697 (77%) | 137 (15%) | 63 (7%) | 2 (0%) | 0 (0%) | 0 (0%) | 1 (0%) |

(b) final-pred (`pred` vs `answer`) accuracy per time value:

| time value | n | acc |
|---|---|---|
| begin | 2177 | 75.7% |
| none | 316 | 71.8% |
| end | 177 | 65.5% |
| middle | 20 | 65.0% |
| latter part | 5 | 60.0% |
| begin, end | 3 | 33.3% |
| beginning, end | 2 | 100.0% |

(c) time-value x duration-bucket cross-tab (counts):

| time value | long | medium | short | total |
|---|---|---|---|---|
| begin | 734 | 746 | 697 | 2177 |
| none | 102 | 77 | 137 | 316 |
| end | 44 | 70 | 63 | 177 |
| middle | 11 | 7 | 2 | 20 |
| latter part | 5 | 0 | 0 | 5 |
| begin, end | 3 | 0 | 0 | 3 |
| beginning, end | 1 | 0 | 1 | 2 |

(d) Rows with time != 'none': 2384. Of those, PE-long-routed (pe_diag not null, i.e. frame selection could consume the hint): 810 (34.0%).

For reference, total PE-long-routed rows in this dump: 912 (33.8% of 2700); of those, 810 (88.8%) also carry a non-'none' time hint.

**Summary (VMME Q2.5):** info['time'] takes values ['begin', 'begin, end', 'beginning, end', 'end', 'latter part', 'middle', 'none'], dominated by 'begin' (2177 rows, 80.6%) vs 'none' (316 rows, 11.7%). Final-pred accuracy on 'none' rows is 71.8% (n=316), different from 'begin' rows at 75.7%. Only 810/2384 (34.0%) of time-hinted rows are PE-long-routed, i.e. the hint is idle (no consumer) on the remaining 1574 rows.


## Part 2 -- VMME Q2VL (dump D), n=2700

(a) info['time'] value set observed: ['begin', 'end', 'latter part', 'middle', 'none']

Overall distribution:

| time value | n | % |
|---|---|---|
| begin | 1392 | 51.6% |
| none | 1007 | 37.3% |
| end | 283 | 10.5% |
| middle | 16 | 0.6% |
| latter part | 2 | 0.1% |

By VMME duration bucket:

| group | n | begin | none | end | middle | latter part |
|---|---|---|---|---|---|---|
| long | 900 | 454 (50%) | 353 (39%) | 81 (9%) | 10 (1%) | 2 (0%) |
| medium | 900 | 474 (53%) | 307 (34%) | 115 (13%) | 4 (0%) | 0 (0%) |
| short | 900 | 464 (52%) | 347 (39%) | 87 (10%) | 2 (0%) | 0 (0%) |

(b) final-pred (`pred` vs `answer`) accuracy per time value:

| time value | n | acc |
|---|---|---|
| begin | 1392 | 70.2% |
| none | 1007 | 73.7% |
| end | 283 | 62.9% |
| middle | 16 | 68.8% |
| latter part | 2 | 100.0% |

(c) time-value x duration-bucket cross-tab (counts):

| time value | long | medium | short | total |
|---|---|---|---|---|
| begin | 454 | 474 | 464 | 1392 |
| none | 353 | 307 | 347 | 1007 |
| end | 81 | 115 | 87 | 283 |
| middle | 10 | 4 | 2 | 16 |
| latter part | 2 | 0 | 0 | 2 |

(d) Rows with time != 'none': 1693. Of those, PE-long-routed (pe_diag not null, i.e. frame selection could consume the hint): 554 (32.7%).

For reference, total PE-long-routed rows in this dump: 912 (33.8% of 2700); of those, 554 (60.7%) also carry a non-'none' time hint.

**Summary (VMME Q2VL):** info['time'] takes values ['begin', 'end', 'latter part', 'middle', 'none'], dominated by 'begin' (1392 rows, 51.6%) vs 'none' (1007 rows, 37.3%). Final-pred accuracy on 'none' rows is 73.7% (n=1007), different from 'begin' rows at 70.2%. Only 554/1693 (32.7%) of time-hinted rows are PE-long-routed, i.e. the hint is idle (no consumer) on the remaining 1139 rows.
