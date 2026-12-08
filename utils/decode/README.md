# utils/decode — Prior-Contrastive Decode-Time Answer Correction

Plug-and-play, flag-gated, training-free **decode-time** answer correction. Enabled with `--enable_decode`;
default off and **byte-identical** to the baseline when off. The frozen VLM is never modified or re-run — the
correction is pure arithmetic over the answer step's option-letter logits.

**Deployed decoder: `selfnorm`** — Self-Normalized Prior-Contrastive Decoding, the zero-tuned-constant
realization used in the clean stack on both benchmarks and both host VLMs (operating points:
[`README.md`](../../README.md)). It is the **only** decoder in the code: `--enable_decode` selects it.

## What the method does

After the VLM produces its first answer token, this subsystem inspects the **option-letter logits** and may
flip the answer to a better-supported option. It compares two logit vectors over the same option letters:

- `z_full` — the answer step's letter logits (conditioned on the selected video frames **and** subtitles), and
- `z_prior` — the same letters' logits from a forward with **no video and no subtitles** (the model's
  parametric / letter-position prior).

The difference between them is *how much the video moved the answer*. Every row is routed by an **agreement
gate** to one of two disjoint arms, and the chosen arm decides the correction in code. Nothing is re-generated.

## Why

A frozen VLM's multiple-choice answer fails in two structured ways that the raw argmax cannot separate:

- On **AGREE** rows (the video and the prior pick the same letter) the pick may be **prior-driven** — the model
  defaulted to a parametrically-likely option that the video evidence does not actually support. Subtracting the
  prior lets the visual evidence override it.
- On **DISAGREE** rows (the video already moved the answer off the prior) the model has done the hard work but
  may land a **thin-margin near-miss** — the runner-up is the better-grounded option. A guarded runner-up flip
  recovers it.

Crucially the contrast is applied in **logit space and self-calibrated per row** (scaled by how much the video
moved the answer), so the same decoder is net-positive on *both* VideoMME and MLVU rather than helping one and
hurting the other.

## Modules

Each file is one responsibility; all are pure tensor logic (no model), so they are 0-GPU unit-testable.

| file | responsibility |
|---|---|
| `selfnorm.py` | **`selfnorm_decide(zf, zp, agree_only=False)` — the deployed decoder** (`--enable_decode`): Self-Normalized Prior-Contrastive Decoding. Both arms, every threshold in units of the row's own logit-σ (`σ = std(z_full)`), **zero dataset-tuned constants**. AGREE: among the plausible set (`softmax(z_full) ≥ mean`), switch to the option the video evidence `e = z_full − z_prior` most endorses, iff `(e_c − e_base)/σ > 1`. DISAGREE: flip to runner-up `t2` iff `(z_full[t1] − z_full[t2])/σ < 1` **and** `e[t2] > e[t1]` **and** `t2` is in the same plausible set. The runner-up clears the same plausibility floor as the agreement arm's candidate, so every comparison is invariant to the logits' arbitrary additive constant. |
| `margin.py` | `letter_margin` — answer-step top1−top2 letter-probability confidence; a log-only diagnostic signal (no decision depends on it in the deployed path). |

`--decode_agree_only` disables the disagreement arm, leaving only the agreement arm. It exists because the
two arms are not calibrated the same way: the agreement arm carries the module's calibrated signal, while
the disagreement arm's runner-up flip is not margin-calibrated. Ablation-only; the deployed rule runs both.

The model-coupled parts (computing `z_prior` from a no-video forward, mapping the returned index back to a
letter) stay in the orchestrator `Logic._decode_decide` / `_apply_decode` (`utils/logic.py`), exactly as the
other plug-and-play operators keep their VLM forwards in `*_predict`. This module is the algorithm only.

## The gate-partition workflow

```
 answer step  ->  z_full  (video+subtitles, option-letter logits)
                  z_prior (no video, no subtitles -> parametric prior, same letters)
                  e = z_full − z_prior  (per-option video evidence),   σ = std(z_full)
                                  │
                                  ▼          argmax z_full  ==  argmax z_prior ?
                 ┌────────────────────────────────┬────────────────────────────────┐
                 │ AGREE  (prior may drive it)     │ DISAGREE (video already moved) │
                 ▼                                 ▼
        plausible set P = {softmax(z_full) ≥ mean}    top-2 by z_full = t1, t2
        c = argmax_{o∈P} e_o                           flip to t2 iff
        flip to c iff (e_c − e_base)/σ > 1             (z_full[t1]−z_full[t2])/σ < 1
                                                        and e[t2] > e[t1] and t2 ∈ P
                 └────────────────────────────────┴────────────────────────────────┘
                                  ▼
                    corrected option letter, or KEEP the baseline answer
```

Both arms are **strict supersets** of the baseline: they only ever change a confidently-gated row, so decode
cannot regress the rows it does not fire on.

## Configuration (`utils/config.py`, `# --- decode ---`)

| Flag | Default | Meaning |
|---|---|---|
| `--enable_decode` | off | Turn on decode-time correction — the `selfnorm` decoder (off ⇒ baseline byte-identical). |
| `--decode_agree_only` | off | Ablation arm: run the agreement arm only, disabling the disagreement arm's runner-up flip. |

`selfnorm` takes **no tuned parameters** (every threshold is in units of the row's own logit-σ). It needs a
host adapter whose `mllm_response` accepts `return_logits`; the Qwen and LLaVA-Video adapters do. The
capability is detected from the adapter's signature, not from the model name.

## Where it is wired in
`utils/config.py` (flag) → `Logic._apply_decode` (`utils/logic.py`, applied after the holistic answer on both
the uniform baseline path and the PE long-video path) → `Logic._decode_decide` (runs the no-video prior
forward, stashes `z_full`/`z_prior` for offline re-scoring, calls `utils.decode.selfnorm_decide`).

## Validation
Deployed operating points live in [`README.md`](../../README.md) (module READMEs link, never restate).
Decode is framed as the **decision-granularity completion** of the unified chance-level-detection method, not an
independent accuracy pillar: `selfnorm` is a small, positive, cross-benchmark and cross-VLM lever whose
per-benchmark effect sits inside single-run CIs (Method §5/§7). Larger long-video gains come from the
code-built temporal operators (`event_order`, `recur_count`), not more decode. Full log and A/B history:
the experiment log under `data/docs`.
