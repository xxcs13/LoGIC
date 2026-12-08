# Interface design — dense re-read → decode (gate-partition + focused discriminator)

Coordinate decision (2026-06-27): the **retrieval/grounding line** owns producing better evidence
(question-conditioned dense re-read + code letter-logit aggregation); the **decode line** owns the
gate-partition decoder (clcd AGREE + MEC-RUF DISAGREE) + the focused discriminator. This spec defines the
contract so the two are decoupled and independently iterable. Design-first; build only after sign-off.

## Why (evidence)
- Decode is at its logit ceiling: clcd VideoMME 73.78% / MLVU 76.83% (MLVU already ≥76%). PDB-2C on PE frames
  is frame-bottlenecked — gold==t2 detection 21% (long) / 34–35% (short/med): the focused re-ask faithfully
  reflects the PE selection, which lacks the t2 evidence. Decode/same-frames cannot recover it.
- OCEV S0 (other thread): option-ROUTING is at chance (CMAG wall); new-evidence channel exists but bounded
  (~25%) and the under-sampled VideoMME-long pool is tens of rows. => the lever is BETTER FRAMES/LOGITS upstream,
  fed into the (working) decode arithmetic. VideoMME 76% remains unlikely; MLVU findNeedle/plotQA are the better fit.

## Contract
Provider (dense re-read) exposes, per row, any subset of:
- `z_full_dense : list[float]`  — 4-way option-letter logits from a holistic forward over the dense/question-
  conditioned frame set (the calibrated MCQA logits the retrieval line already plans to emit). REQUIRED.
- `dense_frames : tensor` (+ `dense_fps`, `dense_size_list`) — the frame set used, for the focused discriminator. OPTIONAL.
Consumer (decode) supplies nothing back; it is pure-arithmetic + an optional focused forward on the provided frames.
`z_prior` is computed by the decode itself (no-video letter prior) and is frame-independent — unchanged.

## Consumption (decode side, all EXISTING code, only inputs swap)
1. Gate-partition `_agmcd_resolve(zf=z_full_dense, zp=z_prior, ...)` — clcd AGREE + tightened MEC-RUF, unchanged.
2. Focused discriminator `_pdb2c_decide(..., video_segments=dense_frames, ...)` — runs the t1-vs-t2 forward on the
   DENSE frames (the only change that can lift gold==t2 detection; same gate tau/gamma).

## Integration point & flag
- New flag `--dense_read` (default off => byte-identical; PE path untouched).
- In `pe_predict` (or a thin `dense_predict` wrapper): if `--dense_read`, call the provider to get
  (z_full_dense, dense_frames), then call the EXISTING `_apply_decode(first_logits=z_full_dense_tensor, ...,
  video_segments=dense_frames, ...)`. Decode arithmetic, modes, and gates are identical to today.
- Provider is injected (e.g. `self.dense_reader`), lazy-imported only under the flag (flag-off stays import-free).

## Offline-exact A/B (so decode iteration stays GPU-free after one run)
- Log `z_full_dense` to out_row (like z_full). Then clcd/jsd/olcd on z_full_dense vs on PE z_full is offline-exact
  => the gate-partition half of the A/B needs NO new GPU run. McNemar: clcd@PE-zfull vs clcd@dense-zfull.
- Only the focused-discriminator-on-dense-frames half needs a GPU run (it is a new forward). Log its {s,margin,t1,t2}
  (already wired) so tau/gamma stay offline-tunable from one run.

## Honest expectation
- MLVU: already ≥76% (clcd); dense-read may add on findNeedle/plotQA. Decode applies cleanly on top.
- VideoMME: dense z_full_dense must beat PE z_full on the (small) under-sampled pool to move the needle; 76% (+57)
  is unlikely per OCEV. Realistic decode-side win = whatever z_full_dense recovers, amplified by the gate-partition.
- Decide continue/kill on the real A/B (clcd@dense vs clcd@PE), not this design.
