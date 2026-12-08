#!/usr/bin/env python3
"""
0-GPU feasibility + accounting for a 'detection-lattice foveation' mechanism on the
Qwen2.5-VL PE answer path. CPU-only, read-only on dumps/code.

Budget plumbing (quoted from code):
  models/utils.py resize_video(video, sample_fps, total_pixels, min_pixels=16*28*28,
                               image_factor=28, maximum_frames=None):
      max_pixels = max(min(VIDEO_MAX_PIXELS, total_pixels/nframes*2.0), int(min_pixels*1.05))
      max_pixels = min(total_pixels, max_pixels)
      resized_h,resized_w = smart_resize(h,w, factor=28, min_pixels=min_pixels, max_pixels=max_pixels)
  Constants: IMAGE_FACTOR=28, MIN_PIXELS(video call)=16*28*28, VIDEO_MAX_PIXELS=587*28*28.
  Deployed calls pass total_pixels = args.total_pixels*28*28 = 16384*28*28, maximum_frames=512.
    - PE path  (models/qwenvl.py frames_to_inputs): nframes = |S| selected frames.
    - Uniform  (utils/mosaic.py holistic_predict):  nframes = min(uniform_frame=450, len).

Token accounting (Qwen2.5-VL image processor, patch_size=14, merge_size=2, temporal_patch_size=2):
  One 28x28 block = one merged spatial token/frame ("blocks", B).
  Frames are paired along time (temporal_patch_size=2) => LLM vision tokens = nframes * B / 2.
  With B at the budget cap (total/nframes*2 blocks): LLM tokens = nframes*(T/nframes*2)/2 = T.
  => whole-clip LLM vision-token budget  T_tok = args.total_pixels = 16384 tokens.
  => cost of one frame at B blocks = B/2 tokens.
"""
import json, statistics as st, os

# ---- constants read from models/utils.py + utils/config.py -----------------
TOTAL_PIXELS_UNITS = 16384          # args.total_pixels (in 28x28 blocks). = LLM vision-token budget T_tok
BLOCK = 28 * 28                     # pixels per 28x28 block (one merged spatial token)
MIN_PIXELS_BLOCKS = 16             # resize_video default min_pixels = 16*28*28  -> per-frame FLOOR (blocks)
VIDEO_MAX_PIXELS_BLOCKS = 587      # VIDEO_MAX_PIXELS = 587*28*28 -> per-frame CEILING (blocks)
T_tok = TOTAL_PIXELS_UNITS         # 16384 LLM vision tokens
UNIFORM_FRAMES = 450               # args.uniform_frame (non-PE holistic path)

def bcap_blocks(nframes, total_blocks=TOTAL_PIXELS_UNITS):
    """resize_video per-frame max_pixels, expressed in 28x28 blocks (the budget-allowed ceiling)."""
    cap = max(min(VIDEO_MAX_PIXELS_BLOCKS, total_blocks / nframes * 2.0), MIN_PIXELS_BLOCKS * 1.05)
    cap = min(total_blocks, cap)
    return cap

def frame_tokens(blocks):
    """LLM vision tokens for one frame at B blocks (temporal_patch_size=2 pairing => B/2)."""
    return blocks / 2.0

# ---------------------------------------------------------------------------
def current_allocation():
    """Per-frame budget-allowed resolution under the DEPLOYED path, for representative nframes.
    B is the budget CEILING; actual = min(source_native, B) (source unknown here => B is an upper bound
    that binds whenever source >= B, which holds for the down-scaled regime)."""
    rows = []
    for label, nf in [("PE |S|=37 (q1)", 37), ("PE |S|=53 (median)", 53),
                      ("PE |S|=68 (q3)", 68), ("PE |S|=96 (max)", 96),
                      ("uniform 450", 450)]:
        B = bcap_blocks(nf)
        tok = frame_tokens(B) * nf
        rows.append(dict(path=label, nframes=nf,
                         blocks_per_frame=round(B, 1),
                         llm_tokens_per_frame=round(frame_tokens(B), 1),
                         total_llm_tokens=round(tok),
                         budget_util_pct=round(100 * tok / T_tok, 1),
                         capped_at_native=(B >= VIDEO_MAX_PIXELS_BLOCKS - 1e-6)))
    return rows

# ---------------------------------------------------------------------------
# Foveation tiers bounded by the detection lattice:
#   L2 = detected (deployed |S|) frames at native ceiling  -> B_L2 = 587 blocks
#   L0 = uniform coverage grid at architectural minimum    -> B_L0 = 16  blocks
B_L2 = VIDEO_MAX_PIXELS_BLOCKS      # 587 blocks  (293.5 tok/frame)
B_L0 = MIN_PIXELS_BLOCKS            # 16  blocks  (8.0   tok/frame)
TOK_L2 = frame_tokens(B_L2)         # 293.5
TOK_L0 = frame_tokens(B_L0)         # 8.0

def foveation_frontier_row(S):
    """Given |S| detections at native ceiling, how many L0 coverage frames fit the residual budget;
    and (reverse) fixing L0 coverage at the current 450-frame uniform grid, what res can L2 afford."""
    l2_tok = S * TOK_L2
    residual = T_tok - l2_tok
    n_L0_fit = residual / TOK_L0 if residual > 0 else 0.0
    # reverse: fix coverage at 450 frames @ floor; residual res for the S detections
    cov_tok = UNIFORM_FRAMES * TOK_L0
    res_for_L2_tok = T_tok - cov_tok
    l2_blocks_with_full_cov = (res_for_L2_tok / S) * 2.0 if S > 0 else 0.0   # tokens/frame*2 = blocks
    # can we afford native detections + full 450-frame minimal coverage simultaneously?
    need = l2_tok + cov_tok
    return dict(S=S,
                l2_tokens_native=round(l2_tok),
                residual_after_L2=round(residual),
                n_L0_coverage_fit=round(n_L0_fit),
                # reverse view
                l2_blocks_if_450cov=round(max(0.0, l2_blocks_with_full_cov), 1),
                l2_native_plus_450cov_tokens=round(need),
                fits_native_plus_full_cov=(need <= T_tok),
                detections_alone_over_budget=(l2_tok > T_tok))

def main():
    data = json.load(open(os.path.join(os.path.dirname(__file__), '..',
                    'm1b_selection_scatter_2026-07-21', 'raw_results.json')))
    rows = data['rows']
    S_list = sorted(len(r['deployed_sel']) for r in rows if r.get('deployed_sel') is not None)
    n = len(S_list)
    def q(p): return S_list[max(0, min(n - 1, int(round(p * (n - 1)))))]
    S_stats = dict(n=n, min=S_list[0], q1=q(.25), median=st.median(S_list),
                   q3=q(.75), max=S_list[-1], mean=round(st.mean(S_list), 1))

    per_row = [foveation_frontier_row(S) for S in S_list]
    def frontier_stat(key):
        v = sorted(r[key] for r in per_row)
        return dict(min=v[0], q1=v[int(.25*(n-1))], median=st.median(v),
                    q3=v[int(.75*(n-1))], max=v[-1])
    frontier = {k: frontier_stat(k) for k in
                ['l2_tokens_native', 'residual_after_L2', 'n_L0_coverage_fit', 'l2_blocks_if_450cov']}
    n_over = sum(r['detections_alone_over_budget'] for r in per_row)
    n_no_full = sum(not r['fits_native_plus_full_cov'] for r in per_row)

    out = dict(
        constants=dict(T_tok=T_tok, block_pixels=BLOCK, min_pixels_blocks=MIN_PIXELS_BLOCKS,
                       video_max_pixels_blocks=VIDEO_MAX_PIXELS_BLOCKS,
                       uniform_frames=UNIFORM_FRAMES,
                       B_L2=B_L2, B_L0=B_L0, tok_L2=TOK_L2, tok_L0=TOK_L0,
                       crossover_S_native_fits=round(T_tok / TOK_L2, 1)),
        S_distribution=S_stats,
        current_allocation=current_allocation(),
        representative_frontier=[foveation_frontier_row(S) for S in [37, 53, 68, 96]],
        frontier_over_150_rows=frontier,
        n_rows_detections_over_budget=n_over,
        n_rows_cannot_fit_native_plus_full_450_coverage=n_no_full,
    )
    with open(os.path.join(os.path.dirname(__file__), 'accounting.json'), 'w') as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))

if __name__ == '__main__':
    main()
