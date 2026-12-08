# LoGIC: Local-to-Global Inference with Decision-Specific Evidence Constraints for Long Video Understanding

LoGIC augments a **frozen** video LLM with a small family of **plug-and-play,
training-free** operators for long-video multiple-choice QA on **VideoMME**, **MLVU** and
**LongVideoBench**. Nothing is fine-tuned: the operators reorganize *evidence* and *decode* around the
frozen VLM. Every operator is a self-contained module behind its own flag, and with all flags off the
pipeline is **byte-identical** to the uniform-frame baseline.

The guiding idea: the VLM perceives local content well but cannot reliably compose global structure over a
long timeline (the order of events, how many times something recurs, which frames actually matter). So the
VLM is asked only for the small, reliable judgments — a holistic answer, a binary "does X happen?" — and
the *composition* happens in code: sort timestamps, count relevance runs, contrast logits, each behind a
gate that fires only on confident, decisive evidence.


---

## Requirements

- Linux, Python 3.11, one NVIDIA GPU with ≥ 32 GB for the 7B hosts (multi-GPU via `torchrun`, one rank
  per GPU).
- Python packages: `requirements.txt` (torch, transformers, decord, flash-attn, …); the reported numbers
  were produced on torch 2.6.0+cu124 / transformers 4.51.3 / Python 3.11.
- The frozen cross-modal encoder: the **Perception-Encoder** package (`perception_models`, imported as
  `core.vision_encoder`); `PE-Core-L14-336` weights are fetched on first use.
- The `llava_video` host additionally needs the **LLaVA-NeXT** package (`llava`). Both it and
  `perception_models` are installed with `--no-deps`: their declared dependency sets are training stacks
  that would pull in unrelated packages and pin down versions the hosts here do not use.

One environment serves every host and benchmark:

```bash
conda create -n pe python=3.11 && conda activate pe
pip install -r requirements.txt
pip install -e /path/to/perception_models --no-deps   # provides core.vision_encoder
pip install --no-deps git+https://github.com/LLaVA-VL/LLaVA-NeXT.git@bce12e47   # for llava_video only
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
```

## Data layout

`--data_path` points at the benchmark root; loaders (`utils/data.py`) expect:

```
data/VideoMME/           videomme/<question json>   data/<youtube-id>.mp4   subtitle/<youtube-id>.srt
data/MLVU/MLVU/          json/<category json>       video/<category>/…
data/LongVideoBench/     lvb_val.json               videos/…                subtitles/…
```

`--task` selects the loader: `videomme`, `mlvu`, `lvb`.

## Frame-embedding cache

Frame selection reads a per-video PE embedding index cached at
`graphs/pe_index/<pe_model>/<video>.pt` (cache key = video name + `--pe_stride`). It is built on demand
during a run and reused across every question, host VLM and benchmark afterwards.

For a large encoder that cannot sit on the GPU next to the VLM, build the index first with the
encoder-only pass:

```bash
python script/build_pe_index.py --pe_model PE-Core-L14-336 --sets vmme_long,mlvu_long
```

This matters for the larger encoders: `PE-Core-G14-448` needs roughly 9 GB for fp32 weights plus batch
activations, which will not sit next to a 7B host on one card. With the index prebuilt, eval sets
`PE_TEXT_ONLY=1` and loads only the text tower. Tune the encoder-pass batch with `$PE_EMBED_BS`
(default 128); lower it for the larger encoders, whose activations scale with batch.

---

## Usage

Every host and every benchmark share one command. Three arguments change: `--model_name` picks the
frozen VLM, and `--task` with `--data_path` picks the benchmark. `--logic` is the only method flag a
deployed run needs — it turns on the whole stack for the chosen task.

The launcher must be `torchrun` even on one GPU: the entry point joins a process group and reads its
rank from the environment, so a bare `python -m logic_rag` has no rank to read.

```bash
# single GPU
torchrun --standalone --nnodes=1 --nproc_per_node=1 -m logic_rag \
    --model_name qwenvl25_7b --task videomme --data_path ./data/VideoMME \
    --output_path eval/exp/my_run --fps 1.0 --checkpoint_every 10 --logic

# multiple GPUs, one rank per GPU, results merged at the end — swap --nproc_per_node
# for the GPU count and leave everything else unchanged
```

**Host — change `--model_name`.** `utils/logic.py` holds the registry that maps each name to its
weights; the 7B hosts are:

| `--model_name` | weights |
|---|---|
| `qwenvl2_7b` | `Qwen/Qwen2-VL-7B-Instruct` |
| `qwenvl25_7b` | `Qwen/Qwen2.5-VL-7B-Instruct` |
| `llava_video` | `lmms-lab/LLaVA-Video-7B-Qwen2` |

The decode module needs an adapter that can return the answer step's logits; the Qwen and LLaVA-Video
adapters do.

**Benchmark — change `--task` and `--data_path` together.**

| `--task` | `--data_path` |
|---|---|
| `videomme` | `./data/VideoMME` |
| `mlvu` | `./data/MLVU/MLVU` |
| `lvb` | `./data/LongVideoBench` |

`script/run_logic.sh` is the same command as a launcher: edit the settings block at its top and run it.

**Output.** Per-rank checkpoints at `<output_path>/<model_name>/<task>/cuda:<rank>.json`, written every
`--checkpoint_every` rows; the merged predictions (`output.json`) and the accuracy summary
(`result.json`) are written when the run finishes. Runs are **resumable** — relaunching the same command
with the same `--output_path` skips the rows already recorded.

**Runtime.** Wall-clock for a full pool on **4× H100 80GB**, one rank per GPU, with the frame-embedding
cache already built:

| benchmark | questions | Qwen2.5-VL-7B | Qwen2-VL-7B |
|---|--:|--:|--:|
| VideoMME | 2700 | 1.7 h | 1.6 h |
| MLVU | 2174 | 1.5 h | 1.5 h |
| LongVideoBench | 1337 | 1.8 h | 1.7 h |

The LLaVA-Video host is roughly twice those figures on the same hardware. The **first** run over a
benchmark is much slower, because it embeds every video's frames while it answers: VideoMME took 10.4 h
and MLVU 7.0 h building their indices, against 1.7 h and 1.5 h once cached. Build the index up front
with `script/build_pe_index.py` to keep that cost out of the eval run. Without retrieval the VLM reads
all `--uniform_frame` frames rather than the ~96 retrieval keeps, so the uniform-frame baseline is by
far the slowest configuration — about 30 h for VideoMME on the same four GPUs.

### Composition

`--logic` turns on the per-task stack below, for every task in the table. Each module package declares
its own row — the tasks it is deployed on and the flags it contributes there — and `--logic` unions
those declarations for the chosen task. Every module flag also works on its own and composes with
`--logic`, which is how the ablations are run.

| Module | flag | MLVU | VideoMME | LongVideoBench |
|---|---|:--:|:--:|:--:|
| Cross-modal retrieval | `--enable_pe_retrieve` | ✓ | ✓ | ✓ |
| Per-frame chance test | `--pe_frame_null` | ✓ | ✓ | ✓ |
| Prior-contrastive decode | `--enable_decode` | ✓ | ✓ | ✓ |
| Grounded event ordering | `--enable_event_order` | ✓ | ✓ | ✓ |
| Recurrence scene-run count | `--enable_recur_count` | ✓ | ✓ | ✓ |
| Order-path query concentration | `--order_concentrate` | ✓ | ✗ | ✗ |

Every module but one now runs wherever the others do, so the stack no longer varies by benchmark except
in a single place. The order-path query concentration is that exception: it engages only on ordering
questions that did *not* take the retrieval route, which is a thin slice on VideoMME and
LongVideoBench, and it is deployed on MLVU alone. Each operator still carries its own trigger
predicate, so enabling it on a benchmark is not the same as it firing there.

### What each flag does

**Modules** — each is independently ablatable and byte-identical when off.

| flag | what it does |
|---|---|
| `--enable_pe_retrieve` | On videos of at least `--pe_min_frames` frames, replaces uniform sampling with cross-modal selection: the question's visual concepts and every answer candidate are embedded, each is scored against the video's frames, and only concepts that beat the video's own chance level are allowed to nominate frames. |
| `--pe_frame_null` | Applies the same chance test one level down. Inside a surviving concept's top-`k`, keeps only the frames whose prominence beats the same floor, and drops a concept that localises nothing. Turns a fixed per-concept quota into an adaptive one without adding a constant. |
| `--enable_decode` | After the answering forward, contrasts the option-letter logits against a second forward that sees neither video nor subtitles. Overrides the answer only when a plausible alternative gains more evidence than the current pick by more than one logit-sigma. Pure arithmetic; the model never re-generates. |
| `--enable_event_order` | For ordering questions, grounds each enumerated event to a timestamp, sorts them in code, and overrides only when every adjacent pair of the derived order is more-likely-than-not in that order. |
| `--enable_recur_count` | For recurrence-counting questions, counts contiguous above-chance relevance runs over the video's own scene segmentation, swept across boundary budgets, taking the modal count. Uses no VLM call and no answer options, so the count is identical on any host model. |
| `--order_concentrate` | On the order path, replaces the default query terms (keywords plus candidates) with the parsed events, so the frame budget concentrates on the event regions the ordering operator will consume. Fires only on videos below the `--pe_min_frames` routing threshold; longer videos already take the retrieval path. |
| `--logic` | Composes the per-task stack above. Individual flags still work and compose with it. |

**Sizes and routing** — these bound how much is examined; none decides what counts as evidence.

| flag | default | meaning |
|---|---|---|
| `--pe_min_frames` | 900 | Frames (@1fps) above which a video takes the retrieval path. |
| `--uniform_frame` | 450 | Frame budget of the baseline answering path. |
| `--pe_k_per_term` | 16 | Frames a concept may nominate. |
| `--pe_global_cap` | 96 | Frames kept after the global re-rank. |
| `--pe_stride` | 2 | Frame-embedding stride, also the index cache key. |
| `--pe_model` | PE-Core-L14-336 | The frozen cross-modal encoder. |
| `--pe_sharpness_tau` | `None` | `None` resolves to the per-video chance level; a float pins a fixed threshold instead. |
| `--fps` | 1.0 | Sampling rate for frame extraction. |
| `--checkpoint_every` | 1 | Rows between per-rank checkpoint writes. |
| `--task_filter` | `None` | Restrict indexing and evaluation to one MLVU category. |

**Measurement-only** — arms of an ablation, or switches for reproducing an earlier run; none is a runnable
configuration of the method itself: `--pe_gate_ablate`, `--pe_null_compose`, `--pe_null_seed`,
`--pe_null_ndirs`, `--pe_col_center`, `--order_vlm_decompose`, `--decode_agree_only`, `--no_subtitle`,
`--stash_step_letter_logits`.

`--pe_gate_ablate` holds the fed-frame count at what the deployed rule produces while it removes the chance
reference. The number of frames fed is the dominant variable in this system, so an arm that let the count
float would mostly re-measure the count rather than the reference; pinning it separates *which* frames get
chosen from *how many*.

---

## The methods

All four are training-free, model-agnostic, flag-gated, independently ablatable, and default **off →
byte-identical**. Each has its own module under `utils/` with a detailed `README.md`.

| Method | Flag | What it does | Module |
|---|---|---|---|
| **PE cross-modal retrieval** | `--enable_pe_retrieve` | Matches the question to *frame pixels* with a frozen Perception-Encoder and surfaces the answer-relevant frames instead of sampling blindly; long videos only. Selection is signal detection against the video's own chance level, at term level (the default) and frame level (`--pe_frame_null`). | [`utils/pe_rag`](utils/pe_rag/README.md) |
| **Prior-contrastive decode** | `--enable_decode` | Corrects the answer at the *decode step* with pure logit arithmetic: subtract the parametric prior on prior-driven rows, guarded runner-up flip on thin-margin rows — no re-run. | [`utils/decode`](utils/decode/README.md) |
| **Grounded event ordering** | `--enable_event_order` (+ `--order_concentrate`) | The VLM cannot compose a full order, so each event is grounded to a timestamp and sorted in code. `order_concentrate` concentrates the frame budget on the parsed events instead of sampling uniformly. | [`utils/event_order`](utils/event_order/README.md) |
| **Recurrence scene-count** (0-VLM) | `--enable_recur_count` | Counting fails holistically, so the video is split into change-point scenes, each scene is scored for cross-modal relevance to the event (frozen encoder, no VLM), and code counts the above-chance relevance runs, sweeping the boundary budget and taking the mode. Deterministic, so the count is identical on any host VLM. | [`utils/recur_count`](utils/recur_count/README.md) |

**How they compose.** `event_order`, `recur_count` and `order_concentrate` are one operator family
targeting the two global structures the VLM cannot compose — order and count. They span two method
classes and stack cleanly because they act at different points in the pipeline: `event_order` and
`recur_count` are **override operators**, each acting only on its own question type and substituting a
code-decided answer within that scope, leaving what the VLM sees unchanged; `order_concentrate` is a
**base-path** member — it changes *which frames* the VLM answers an ordering question over. Order and
count never co-fire, and each flag stays independently ablatable.

### Baseline answering path

Every row the operators do not own — the short/medium videos retrieval does not route, and the
non-structural long-video questions — is answered by the **uniform-frame holistic answer**: the frozen VLM
answers over a uniform `--uniform_frame` grid, sharing the same decode tail as the retrieval path. No
per-chunk sub-question probing, no chunk-count, no retrieve/refine. This is the no-flag default behaviour
(`Logic.holistic_predict`), and the operators override on top. There is no borrowed retrieval algorithm in
the pipeline — frozen VLM plus these operators only.

### Inside cross-modal retrieval: chance-detection selection (`--pe_frame_null`)

The original selection had two mechanisms doing one job: a *weak-subquery filter* (drop a term whose whole
similarity profile is flat) and a *fixed top-k quota* (every surviving term contributes exactly `k`
frames). Both approximate the same underlying question — *does this particular frame match this term
better than chance?* — asked at the wrong granularity: a barely-surviving term still injects `k` frames
even when only a couple of them stand out.

`--pe_frame_null` asks the chance question **per frame**. A frame is kept for term *j* iff its prominence
`sim_ij − mean_i(sim_ij)` exceeds the video's own **chance-null** — the prominence random unit text
directions achieve against this video's frames, the same a-priori noise floor the term filter already
uses, so no new constant is introduced. One rule then subsumes both mechanisms: a term with zero detected
frames drops out (the old filter), and a term with few genuine detections contributes only those (an
adaptive quota, k ≤ `--pe_k_per_term`). It replaces the per-term top-k rule inside
`utils/pe_rag/retrieve.py::_select_topk`; term construction upstream and the global cap downstream are
untouched.

### Design principles

- **Frozen VLM, training-free.** No SFT / RL / learned verifier. The Perception-Encoder is used purely as
  an off-the-shelf similarity function, the way a text retriever's embedding model is used in text RAG.
- **Reliable atom + code decides.** The VLM is asked only for judgments it is reliable at; the composition
  (sort / count / contrast) is deterministic code.
- **Strict-superset gate.** An operator overrides the baseline only when the grounded evidence is both
  confident and decisive, so it cannot regress the rows it does not fire on and operators stack without
  fighting.
- **No tuned constants.** Every decision threshold is an a-priori physical quantity (logit-σ, P > 0.5, the
  per-video chance null, ±1 count); the remaining values are budget and estimator sizes, identical on
  every host and benchmark.
- **Plug-and-play, flag-off byte-identical.** Each method bolts onto the frozen pipeline behind a flag and
  can be turned on and off in isolation; with every flag off the run reproduces the baseline bit-for-bit.

---

## Project structure

```
logic/
├── logic_rag.py            # entry point: per-question routing + the operator hooks
├── README.md               # this file
│
├── utils/
│   ├── config.py           # all CLI flags (one block per method)
│   ├── data.py             # VideoMME / MLVU / LongVideoBench dataset loaders
│   ├── logic.py            # orchestrator: holistic answer + thin per-operator predict() methods
│   ├── prompts.py          # prompt templates
│   │
│   ├── pe_rag/             # ► cross-modal frame retrieval           (--enable_pe_retrieve)
│   ├── decode/             # ► prior-contrastive decode correction   (--enable_decode)
│   ├── event_order/        # ► grounded event ordering               (--enable_event_order)
│   └── recur_count/        # ► recurrence scene-count                (--enable_recur_count)
│
├── models/                 # per-VLM adapters: qwenvl, llavavideo
├── script/                 # run_logic.sh launcher + build_pe_index.py
├── ablation/               # 0-GPU analyses (analysis/) + GPU arm launchers (scripts/)
├── data/docs/              # the experiment log and design documents
├── graphs/pe_index/        # per-video frame-embedding cache (built once, reused)
└── eval/                   # run outputs
```

### How a question flows (`logic_rag.py`)

1. **Route by length.** Long video + `--enable_pe_retrieve` → the retrieval path (`Logic.pe_predict`)
   selects the answer-relevant frames. Short/medium → the uniform-frame holistic path
   (`Logic.holistic_predict`).
2. **Holistic answer.** The frozen VLM answers over the selected frames; under `--enable_decode` the
   answer-step option-letter logits are corrected at decode time (`utils.decode`).
3. **Specialist operators (gated, in order).** `event_order` → `recur_count`. Each fires only on its own
   question type and behind its gate; otherwise the holistic answer passes through unchanged.

### Adding an operator

Create `utils/<name>/` with the pure logic and a `README.md`, add a thin `Logic.<name>_predict` that does
any VLM forwards and calls your module, register its `--enable_<name>` flags in `utils/config.py`, and
wire one gated call in `logic_rag.py`. Give the package a `DEPLOYED` table naming the tasks it ships on
and the flags it contributes there, so `--logic` picks it up. Keep the decision in code and the gate a
*video* signal — and verify flag-off byte-identical.
