# utils/event_order — Grounded Event Ordering

Training-free, plug-and-play, flag-gated answer module for **temporal-ordering** multiple-choice
questions ("arrange these events in the order they occur in the video").

## Why
On ordering questions the frozen VLM holds only *partial* order knowledge: when it is wrong it usually
mis-ranks a single adjacent pair (its wrong option is the closest-to-gold permutation far above chance).
It can roughly tell *what* happens but not reliably *compose* the full order in one shot. So instead of
asking the VLM for the order, we **ground each event to a timestamp and sort in code** — the deterministic
sort supplies the composition the VLM cannot.

## How
For each ordering question, on top of the baseline's holistic answer:

| step | module | what it does |
|---|---|---|
| decompose | `decompose.py` | parse the N enumerated events and the candidate orderings from the question/options (free, no LLM) |
| localize | `localize.py` | Perception-Encoder text↔frame match → each event's best frame → timestamp (1 fps); also returns `esim`, the events' mutual visual similarity. Reuses `utils.pe_rag`. |
| aggregate | `aggregate.py` | sort events by timestamp → derived order → pick the option with the closest ordering (min Kendall-τ). **Pure code; the VLM is never asked for the order.** |
| gate | `gate.py` | override the VLM answer **only** when the grounded order is trustworthy (below) |

### Notations `decompose.py` reads
Either the question stem enumerates the events (`(1) … (2) …`, `(a) … (b) …`, `① … ② …`) and the options
reference them by index (`A. 2->1->3->4`, `A. ②①④③`), or the options name the events directly
(`A. abseiling --> milking cow --> …`, or comma-separated `A. Pizza parlors, dice, the UN emblem`). The
comma / `;` / `、` form is a fallback used only when no arrow is present. Two guards keep the operator off
open-ended questions: the stem must read as an ordering request, and the options must be clean permutations
of one shared event set — so options naming *different* sets (`A. US, Italy, France` vs
`D. Australia, UK, USA`) are rejected. Events are read from the stem when enumerated there; only for the
"name the order in the options" phrasing are they taken from the options.

`vlm_decompose.py` (`--order_vlm_decompose`) replaces that parsing with one text-only host-VLM forward,
then resolves each option into a permutation in code. It ends in the same validity requirement — every
option must be a full permutation of the event set — so a decomposition that fails it yields nothing and
the operator abstains exactly as the parser does.

## Gate (strict superset of the baseline)

The **weakest-link** gate (`gate.py::should_override_link`) is the only gate in the code — parameter-free.
Each event is localized to a probability distribution over the time-ordered frames (softmax of its z-scored PE
relevance profile); for adjacent events (a, b) in the derived order, `P(a≺b) = Σ_t p_a(t)·P(τ_b > t)`. Override
the holistic answer **only** when all hold:
1. **disagreement** — the grounded answer differs from the VLM's.
2. **weakest link** — every adjacent pair is more-likely-than-not correctly ordered: `min P(a≺b) > 0.5`
   (0.5 = the a-priori probability midpoint, not a tuned constant).
3. **strict order** — the localized timestamps are strictly ordered (`min adjacent gap > 0`): two events
   grounded to the same frame carry no ordering information for that pair.

Otherwise keep the VLM answer — a strict superset of the baseline, with **zero tuned constants**.

## Use
```
python logic_rag.py ... --enable_event_order
```
Default OFF → **flag-off byte-identical** to the baseline. Orchestrated by `Logic.order_predict`
(`utils/logic.py`), which consumes the holistic answer and returns the grounded answer or the holistic one via
the parameter-free `link` gate (the only gate; no tuning flags). The PE encoder is shared with `--pe_model`, the
frame stride with `--pe_stride`.

## Validation
Deployed operating points live in [`README.md`](../../README.md) (module READMEs link, never restate); the
per-iteration A/B history and the gate-signal diagnostics are in `data/docs/logic_experiments.md`. The
operator posts the family's largest single MLVU step (the `order` subcategory), confined to enumerate-separable
ordering questions; it recovers the PE-localizable order errors and abstains on the visually-similar events PE
and the VLM both conflate.

## Companion operator — order concentration (`--order_concentrate`, MLVU)
A **base-path** member of the ordering family (orchestrated by `Logic.order_concentrate_predict`, reusing
`pe_predict`; no file in this module). On an ordering question it parses the enumerated events and concentrates
the PE frame budget on their regions (per-event top-k union) instead of spreading it uniformly, so
the frozen VLM sees each event clearly enough to order them. Unlike the override gates above it changes *what the
VLM answers over*; the `event_order` gate still runs on top. Deployed on the MLVU clean stack.

**It fires only where the PE answer path did not.** The call is gated on `not use_pe`, so a video that
already took the long-video PE path (at least `--pe_min_frames` frames) never reaches it — those rows run
`pe_predict` with the default keyword+candidate query terms, and only the `event_order` override applies
afterwards. Concentration therefore covers exactly the ordering questions on videos below the PE routing
threshold. It also falls through to the baseline path when the events do not parse.

## Benchmark generalization & reach
The *method* is benchmark-agnostic; only the **parser** (`decompose.py`) is phrasing-specific — MLVU uses
`(1)`/`(a)` stems and `A → B → C` arrows; VideoMME adds **circled-digit** `①②③` stems and **comma/`;`/`、`-named**
options, purely additively (MLVU parsing stays byte-identical). The family converts cleanly where the question
**enumerates the events to sort** and they are **temporally separable** (the MLVU win). On VideoMME-long the
ordering events are visually-similar near-duplicate steps that no video-grounding gate can separate — measured:
a strictly *better* localization atom still nets 0, because the binding constraint is the gate, not the atom —
so event_order is a safe wash there. See the experiment log for the full reach analysis.
