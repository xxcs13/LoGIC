# utils/recur_count — Recurrence Scene-Run Count (0-VLM)

Training-free, plug-and-play, flag-gated count operator for **recurrence-counting** questions
("how many times does the scene of 'X' appear in the video?"). It reads the count off the **topology of the
frozen Perception-Encoder's cross-modal relevance signal** — **no VLM call**.

## Why
A window-based count (one COUNT per retrieval window, summed) **double-counts**: an occurrence spanning
a window boundary is counted in two windows, and the sum grows with the number of windows. Per-window
*counting* also inherits the VLM's ±1 perceptual error, and counting MC options are consecutive integers
so ±1 = wrong option.

A **VLM binary-presence** count (ask "does X happen in this scene?" per scene, count the yes-es) fixes
the double-counting but is **model-dependent**: different host VLMs systematically under- or over-count,
so the answer does not transfer across VLMs.

This module removes the VLM from the count entirely. The count is a deterministic function of the PE geometry,
so it is **identical on any host VLM** (transfers by construction), cheaper (no per-scene forward passes), and
carries **zero tuned constants**.

## How (`segment.scene_run_count`; pure PE + code)
For a recurrence-counting question the count = the number of **contiguous above-chance-null relevance runs** in
the video's scene sequence, read at a swept granularity:

| step | what it does |
|---|---|
| **segment** (`scene_bounds_from_emb`) | adjacent-frame PE-cosine change-points → contiguous scenes (an occurrence never spans a cut). |
| **relevance** | mean-embed each scene, score by cosine to the PE-embedded event phrase. |
| **detect** | a scene is "on" iff its relevance exceeds the per-video **chance-null** — the prominence random unit text directions achieve against this video's scenes (isotropic noise floor; zero new constants). |
| **count** | number of **contiguous on-runs** (each run = one temporal occurrence). |
| **sweep** | do the above at every boundary budget from one up to the video's own threshold-qualified change-point count, and take the **mode** run-count — the scale-space plateau where all occurrences are resolved before noise over-segments. |
| **answer** | `count_to_letter`: nearest numeric MC option. **The count uses NO option/answer information; the letter map is the only place options are read.** |

**Parameter-free**: the sweep's boundary budget starts at one and extends to the number of adjacent-frame
similarities below the median-minus-standard-deviation criterion. The upper bound is floored at one so that
at least one boundary is retained when possible; if no position satisfies the criterion, the lowest-
similarity position is used as a fallback. No option-derived granularity: the sweep bound must not read
option/answer information.

## Use
```
python logic_rag.py ... --enable_recur_count
```
Default OFF → **flag-off byte-identical** to the baseline (the hook is gated; the module is imported lazily).
Orchestrated by `Logic.recur_count_predict` (`utils/logic.py`), wired in `logic_rag.py`. Fires **only** on
recurrence-counting questions (`count.is_recurrence_count`, which includes the MLVU T2/T3 templates);
everything else is unchanged. Deterministic, so the deployed answer equals the offline answer. The PE encoder is shared with `--pe_model`, the frame stride with `--pe_stride`; frame embeddings are
cached in `graphs/pe_index/` (built once, reused).

## Validation
The count is deterministic 0-VLM, so it is byte-identical across Qwen2.5-VL and Qwen2-VL on the count
subset of a benchmark. Deployed accuracies and the cross-model validation live in
[`README.md`](../../README.md) (single source of truth; not restated here).

**Where the premise is weaker.** MLVU recurrence is a clean PE-matchable "scene of X appears" template.
VideoMME recurrence questions are varied and mostly short/medium, so PE-text localizes the event less
reliably and the trigger predicate admits rows the count cannot resolve; the operator is routed there
but its scope is small and its measured contribution on that benchmark is negative. Measured numbers:
the experiment log under `data/docs`.
