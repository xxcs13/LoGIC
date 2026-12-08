# utils/pe_rag — Perception-Encoder cross-modal frame retrieval

Plug-and-play, flag-gated long-video answer path. Enabled with `--enable_pe_retrieve`; default off and
byte-identical to the baseline when off. The frozen VLM is never modified.

## What the method does

Uniform sampling spends the fixed frame budget blindly across the whole timeline, so the few
answer-bearing moments of a long video arrive diluted or not at all. This subsystem matches the
question text **directly to the frame pixels** using a frozen image–text encoder (Perception-Encoder,
`PE-Core-L14-336`), so answer-relevant frames are surfaced **precisely** (a small set of the single
most relevant frames) wherever they sit in the video.

It runs **only on long videos** — videos with at least `--pe_min_frames` frames @1fps take the PE path
(**default 900**; short/medium fall through to the baseline). For such a video the answering pass becomes:
build a handful of visual sub-queries from the question and answer options, score every frame against them with
the encoder, keep the ~96 most relevant frames, and hand exactly those frames to the VLM for one holistic
answer. Short and medium videos are left on the unchanged baseline path (the precise selection helps long videos
but hurts short/medium, where uniform sampling already covers the content).

**Selection is signal detection against the video's own chance level.** The deployed stack keeps a sub-query (or
a frame) only when its match beats what a *random* text direction achieves against this video's frames — the
per-video isotropic **chance-null**, a-priori and dataset-free. The test has two granularities and the
selection applies exactly one of them: term-level (the flag-off path) drops a sub-query whose whole
profile is no peakier than chance; frame-level (`--pe_frame_null`, what the deployed stack runs) instead
turns the fixed top-`k` quota into an adaptive one, keeping per sub-query only the frames whose
prominence beats chance (see the config table and `retrieve.py` below).

The encoder is frozen and off-the-shelf, used purely as a similarity function, the way a text retriever's
embedding model is used in text RAG. Frame embeddings are precomputed once per video and cached on disk, so at eval time
only the lightweight text tower runs (set `PE_TEXT_ONLY=1` to drop the vision tower from memory once the
index is built).

## Modules

Each file has a single responsibility. `encoder.py` is the only encoder-specific code; everything else is
plain tensor / cache logic and is encoder-agnostic.

### `encoder.py` — load the encoder and produce embeddings
- `get_pe(model_id)` — load and cache the Perception-Encoder model, its image transform, and its text
  tokenizer. Under `PE_TEXT_ONLY=1` it discards the vision tower (frame embeddings come from the disk
  cache, so only the text tower is needed at eval time).
- `embed_text(strings)` — tokenize a list of short query phrases and return one L2-normalized embedding
  per phrase, shape `[M, D]`. The text tokenizer truncates at 32 tokens, so query phrases must be short.
- `embed_frames(frames)` — convert a `[T, C, H, W]` frame tensor to PIL, apply the encoder's image
  transform, and return one L2-normalized embedding per frame, shape `[T, D]`, computed in batches.

Because both towers L2-normalize their outputs, a dot product between a text embedding and a frame
embedding is exactly their cosine similarity.

### `index.py` — per-video frame-embedding cache
- `video_frame_embeddings(video_name, raw_video, stride=2)` — the offline "parse". It samples one frame
  every `stride` frames, embeds them with `embed_frames`, and caches the result to
  `graphs/pe_index/<model>/<video>.pt`. On a cache hit it loads instead of recomputing. Returns
  `(emb [N, D], frame_idx [N])`, where `frame_idx` maps each embedded row back to its index in the raw
  frame array. The cache key is the video name, so the index is built once and reused across every
  question and every VLM. A two-video in-memory LRU sits in front of the disk cache, because
  `pe_predict`, `localize_events` and the scene segmentation each load the same file on a single row.

### `frames.py` — frame-collection view of the index; the retrieval entry point
Frames are scored independently: selection consults only the frame×sub-query cosine, so no relation
between frames is ever stored or used.
- `FrameSet.from_video(video_name, raw_frames, stride, model_id, fps)` — build from the cached frame
  index (no re-embedding). Holds the frames with their PE embeddings as features.
- `FrameSet.select(qterms, *, k_per_term=16, global_cap=96, weak_filter=True, sharpness_tau=0.05,
  model_id="PE-Core-L14-336", frame_null=False, gate_ablate=None, compose_null=False, null_seed=0,
  null_ndirs=64, col_center=False)` — embeds the query phrases with `embed_text`, forms the frame×query
  cosine matrix, and delegates the ranking to `_select_topk` (via `select_from_sims`, the model-free,
  offline-testable core). Every argument after `qterms` is keyword-only.

  Note the two different defaults for the drop threshold. The **function**'s own default is the fixed
  `0.05`; the **deployed** path never uses it, because `Logic.pe_predict` always passes
  `sharpness_tau=--pe_sharpness_tau`, whose CLI default is `None`. `None` resolves the threshold to the
  per-video chance-null via `chance_sharpness`; a float pins a fixed threshold instead (ablation). The
  remaining keyword arguments carry the measurement-only ablation arms.

### `retrieve.py` — turn similarities into a frame selection
- `chance_sharpness(frame_emb, k)` — the per-video **chance-null**: the mean peak-sharpness that random unit
  text directions score against this video's frame geometry (a signal-detection noise floor with no dataset
  constant; the fixed seed only makes it deterministic per video). This is the `tau` the deployed filters use.
- `_select_topk(sims, ...)` — the pure-tensor core (no model; offline-testable). Given the
  `[N frames × M sub-queries]` cosine matrix it:
  1. **Per sub-query, take its top `k_per_term` frames.** Each sub-query independently nominates the
     frames it matches best.
  2. **Drop sub-queries with a flat similarity profile.** For a sub-query it computes
     `peak_sharpness = mean(its top-k similarities) − mean(its similarities over all frames)`. A small
     value means the sub-query scores about the same on every frame, i.e. it does not distinctively
     match anything; when `weak_filter` is on, such a sub-query (sharpness `< sharpness_tau`) is removed
     so its undifferentiated nominations cannot dilute the selection. **Deployed:** `sharpness_tau` defaults to
     the per-video chance-null (`None`), not a fixed float. If every sub-query is dropped, it
     falls back to the single sub-query with the strongest peak.
  3. **Union the surviving sub-queries' nominated frames** into one candidate set.
  4. **Globally re-rank and cap.** Each candidate frame is scored by its maximum cosine across the
     surviving sub-queries (its best evidence for any sub-query), and the top `global_cap` frames are
     kept. This bounds the count handed to the VLM and keeps the globally most relevant frames rather
     than an even split per sub-query.

  Returns the selected raw-frame indices in ascending (temporal) order.

  **`frame_null` (`--pe_frame_null`; deployed stack).** When set, step 1's fixed top-`k` quota becomes a
  per-frame chance test: within a sub-query's top-`k`, keep only frames whose prominence (`sim − column mean`)
  exceeds the same `tau`; a sub-query with **zero** detected frames drops out. One rule then subsumes both the
  weak-sub-query filter and the fixed quota — an adaptive `k ≤ k_per_term`, zero new constants.

## Inference workflow (long-video answer path)

### In words

When a question arrives for a long video, it is answered in a single retrieve-then-read pass. The system
first turns the question together with its multiple-choice options into a small set of short, concrete
**visual phrases** — one for each answer hypothesis, plus the salient entities and actions the question is
about — so the search target is expressed as things that can actually be seen on screen rather than as
abstract wording. Every frame of the video has already been embedded into a shared image–text space by a
frozen Perception-Encoder, and the same encoder embeds each visual phrase; because frames and phrases live in the
same space, the relevance of any frame to any phrase is simply their cosine similarity. The system
computes this similarity for all frames against all phrases, giving each phrase a relevance profile over
the entire timeline.

Each phrase then **nominates** the handful of frames it matches most strongly. A phrase whose relevance is
spread evenly across the video — high everywhere or low everywhere — is not pointing at any particular
moment, so it carries no localizing information and is **discarded** before its undifferentiated
nominations can wash out the selection; if discarding would remove every phrase, the phrase with the
strongest single match is kept as a fallback. The frames nominated by the surviving phrases are **pooled**
together, and each pooled frame is scored by the strongest evidence it has for any one phrase. Keeping the
highest-scoring frames up to a fixed budget yields a compact, temporally ordered set of the most
answer-relevant moments — about ninety-six frames — and only these are shown to the model, which reads
them together and selects the answer.

Nothing about the model is changed: the encoder is used purely as a relevance function between text and
pixels, the per-frame embeddings are computed once per video and reused for every question, and the whole
procedure runs only on long videos, where this precise selection beats sampling frames across the timeline.

### Step by step

This is what runs inside `Logic.pe_predict` (`utils/logic.py`) when `--enable_pe_retrieve` is set and the
video is long. Flag defaults: `pe_stride=2`, `pe_k_per_term=16`, `pe_global_cap=96`, `pe_sharpness_tau=None`
(= per-video chance-null), `pe_min_frames=900` (routing threshold), `pe_model=PE-Core-L14-336`. The
**deployed** stack additionally sets `--pe_frame_null` (adaptive per-sub-query quota).

1. **Build the sub-queries (`qterms`).** Take the router keywords for this question (the entity/scene/
   action terms produced by the question router, falling back to the raw question if none) and append
   every multiple-choice candidate. Each candidate is itself a visual hypothesis, so the sub-queries
   jointly cover the evidence needed to decide among all options. A candidate's letter prefix is stripped
   only when it matches that candidate's own letter (`"A. foo"` under letter `A`), so a body that merely
   looks letter-prefixed — `"D. W. Griffith ..."` — is kept whole; if the letter and candidate counts
   disagree, nothing is stripped.
2. **Get the frame embeddings.** Call `video_frame_embeddings(video_name, raw_frames, stride=2)` — a disk
   cache hit returns `frame_emb [N, D]` and `frame_idx [N]` immediately; otherwise they are computed once
   and cached. `N` is one frame every 2 seconds of the video.
3. **Embed the sub-queries** with the encoder's text tower → `text_emb [M, D]`.
4. **Score every frame against every sub-query.** `sims = frame_emb @ text_emb.T` → an `[N × M]` cosine
   matrix.
5. **Per-sub-query top-k.** Each sub-query nominates its `k_per_term=16` highest-cosine frames.
6. **Chance-null sub-query filter.** Drop any sub-query whose peak-sharpness falls below the threshold (flat
   profile → matches nothing distinctive); fall back to the single sharpest sub-query if all are dropped.
   The threshold is the per-video chance-null by default (`pe_sharpness_tau=None`); a float sets a fixed
   threshold instead (ablation). Under `--pe_frame_null` this becomes a per-frame chance test with an
   adaptive quota.
7. **Union + global re-rank + cap.** Union the surviving nominations, score each frame by its max cosine
   over the surviving sub-queries, and keep the top `global_cap=96`. Result: **≤96 raw-frame indices**,
   sorted in temporal order.
8. **Feed the selected frames to the VLM.** The ≤96 selected raw frames are converted into the model's
   own video input by its `frames_to_inputs(...)` (model-agnostic feeding), and the frozen VLM answers
   the question holistically over just those frames, returning the chosen option letter.

### Diagram

```
 LONG video (≥900 frames @1fps)               question + multiple-choice candidates
          │ raw frames                                    │
          ▼                                               ▼  build sub-queries q1..qM
  video_frame_embeddings (index.py)            router keywords + candidate texts
   stride=2 · disk cache
          │                                               │
          ▼                                               ▼
  frame_emb [N x D]  (L2-norm)                    embed_text (encoder.py)
          │                                          text_emb [M x D] (L2-norm)
          └───────────────────────┬──────────────────────┘
                                  ▼
              sims = frame_emb · text_emb^T   =   [ N frames x M sub-queries ]  (cosine)
                                  │
                                  ▼     FrameSet.select -> _select_topk (frames.py / retrieve.py)
   ┌──────────────────────────────────────────────────────────────────────────┐
   │ 1. per sub-query qj  -> its top k_per_term=16 frames                       │
   │ 2. peak-sharpness(qj) = mean(top-k sims) - mean(all sims)                  │
   │       sharpness < chance-null  ->  DROP qj   (flat = non-specific)         │
   │       (all dropped -> keep the single sharpest sub-query)                  │
   │ 3. UNION surviving sub-queries' nominated frames  ->  candidate set        │
   │ 4. score each candidate = MAX cosine over surviving sub-queries            │
   │       ->  keep top global_cap = 96                                         │
   └──────────────────────────────────────────────────────────────────────────┘
                                  ▼
                      <= 96 raw-frame indices (temporal order)
                                  ▼
                 frames_to_inputs(...)   ->   model-specific video input
                                  ▼
                  frozen VLM  ->  one holistic answer (option letter)
```

## Configuration (`utils/config.py`, `# --- pe_rag ---`)

| Flag | Default | Meaning |
|---|---|---|
| `--enable_pe_retrieve` | off | Turn on the PE long-video path (off ⇒ baseline byte-identical). |
| `--pe_model` | `PE-Core-L14-336` | Encoder checkpoint (the validated operating point; G14-448 did not improve it). |
| `--pe_stride` | `2` | Frame-embedding stride (also the cache key). One embedded frame per 2 s. |
| `--pe_k_per_term` | `16` | Frames each sub-query nominates. |
| `--pe_global_cap` | `96` | Frames kept after the global re-rank (the count fed to the VLM). |
| `--pe_sharpness_tau` | `None` (= per-video chance-null) | Weak-sub-query drop threshold. Default `None` resolves to the per-video **chance-null** (`chance_sharpness`) — a signal-detection noise floor with no dataset constant (**deployed, both benchmarks**). A float sets a fixed threshold instead (fixed-threshold ablation). |
| `--pe_frame_null` | off | **Deployed.** Per-frame chance detection inside each sub-query's top-`k`: keep only frames whose prominence beats the same `tau`; a sub-query with zero detections drops. Unifies the weak filter + fixed quota into one adaptive rule. |
| `--pe_min_frames` | `900` | PE-path routing threshold in frames @1fps (**deployed**). |

Measurement-only flags select arms of the chance-reference ablation and are not deployable
configurations: `--pe_gate_ablate` (ablate the reference at a held frame count), `--pe_null_compose`
(run both chance-reference granularities instead of frame-level replacing concept-level),
`--pe_null_seed` and `--pe_null_ndirs` (the random directions the floor is estimated from), and
`--pe_col_center` (rank on mean-centered similarities; only meaningful with `--pe_gate_ablate`). See
[`ablation/README.md`](../../ablation/README.md).

`--stash_step_letter_logits` also sits in this config block. It is log-only: on the PE answer forward it
stashes every generated step's option-letter logits (plus step-0 letter-variant logits) into the output
row for offline comparison of logit-extraction schemes. No decision path reads it, and only the PE answer
forward fills it — the baseline path resets it to `None`.

Deployed operating points and per-benchmark flag stacks: [`README.md`](../../README.md).

## Where it is wired in
`utils/config.py` (flags) → `logic_rag.py` (length routing: long videos with `--enable_pe_retrieve` take
the PE path) → `Logic.pe_predict` (`utils/logic.py`, the workflow above) →
per-model `frames_to_inputs` in `models/<model>.py` (feeds the selected frames to that VLM).
