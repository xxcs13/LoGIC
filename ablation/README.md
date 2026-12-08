# ablation/ — reviewer-requested ablations and their analyses

Everything needed to reproduce the ablation study lives here. Deployed behaviour stays in `utils/`;
this directory holds only the launchers, the offline analyses, and the reproduction notes.

```
ablation/
  analysis/   0-GPU analyses over deployed dumps (no model, no GPU, rerunnable any time)
  scripts/    launchers for the GPU arms; each writes to eval/exp/<name>_<date>/
```

Results always land in `eval/exp/`, never here, so this directory stays small and diffable.

## analysis/ — 0-GPU

| script | question it answers |
|---|---|
| `operator_attribution.py` | Per-operator Resolved / Corrected / Harmed / overall contribution, for every deployed cell. The per-operator sum reproduces the cumulative structural step exactly, which validates the decomposition. |
| `decode_prior_informativeness.py` | Is the prior-contrastive decoder's premise (the prior has an opinion worth contrasting) satisfied on every benchmark? Also validates that offline re-scoring reproduces the deployed decoded answer. |
| `decode_variants.py` | Compares principled decoder variants (evidence-scale normalizer, agreement-arm only) against the deployed rule on all six cells, under the 4-cell adoption bar. |
| `paired_ab.py` | Paired A/B between two deployment dumps: overall delta, exact McNemar, per-type split, fed-frame counts, and the out-of-scope control. Takes two `output.json` paths. |
| `gate_shape.py` | What the concept-admission gate does per question type: concepts kept and dropped, how often every concept is dropped (the single-best-qterm fallback), fed frames, and how often the global cap binds. |
| `null_order_curve.py` | The chance null's order-statistic curve, and which point of it each admission rule compares a frame against. |

The other `decode_*.py` scripts each re-score one decoder variant family offline against the deployed
rule; their verdicts are recorded in `data/docs/logic_experiments.md`.

**Read the out-of-scope control in `paired_ab.py` before quoting any effect size.** A retrieval flag
can only reach rows where the PE gate fired; rows where it did not are a matched null control from the
same two deployments, and on VideoMME they have been measured moving 0.33pp on their own. A headline
delta smaller than that swing is not evidence about the flag.

Run any of them with the project python:

```bash
/share/miniconda3/envs/pe/bin/python ablation/analysis/<script>.py
```

## scripts/ — GPU arms

Each launcher takes no arguments, runs in tmux, and writes both a log and the result JSON under
`eval/exp/`. They are thin: the behaviour they select is a flag on the deployed code, so an arm can
always be reproduced by reading its one-line command.

| script | arms |
|---|---|
| `run_gate_ablation.sh` | Retrieval gate ladder at a matched frame budget: raw top-k, + concept-level chance reference, + frame-level chance reference. |
| `run_null_granularity.sh` | Chance-reference granularity arms: concept-level only, frame-level only, or both composed. |
| `queue_mlvu_ladder.sh` | Chains the MLVU ladder arms on two GPUs, each waiting on the previous run's result.json. |

## Conventions

- Every arm is flag-gated on the deployed code and byte-identical with the flag off.
- Every arm has a pre-registered success/kill threshold recorded in `data/docs/logic_experiments.md`
  BEFORE it is launched.
- Frame-budget-changing and frame-budget-preserving arms are never mixed in one comparison: the fed
  frame count is the dominant variable in this system, so any selection comparison holds it fixed.
