import argparse

# Flag semantics, deployed operating points and per-module mechanism: README.md.

def get_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--model_name', default="qwenvl25_7b")
    parser.add_argument('--output_path', default="./eval")
    parser.add_argument('--task', default="mlvu")
    parser.add_argument('--data_path', default="./data")
    parser.add_argument('--uniform_frame', type=int, default=450)
    parser.add_argument('--fps', type=float, default=1.0)
    parser.add_argument('--total_pixels', type=int, default=16384)
    # Baseline-path frame cap for non-Qwen hosts; Qwen uses resize_video/maximum_frames instead.
    parser.add_argument('--max_agg_frames', type=int, default=128)

    # --- pe_rag ---
    parser.add_argument('--enable_pe_retrieve', action='store_true', default=False)
    parser.add_argument('--pe_model', type=str, default='PE-Core-L14-336')
    parser.add_argument('--pe_stride', type=int, default=2)            # verified against the cache payload; mismatch re-embeds
    parser.add_argument('--pe_k_per_term', type=int, default=16)
    parser.add_argument('--pe_global_cap', type=int, default=96)       # frames fed to the VLM
    # None resolves to the per-video chance level inside select_from_sims; a float pins it.
    parser.add_argument('--pe_sharpness_tau', type=float, default=None)
    parser.add_argument('--pe_frame_null', action='store_true', default=False)
    parser.add_argument('--pe_null_compose', action='store_true', default=False)   # ablation-only
    parser.add_argument('--pe_null_seed', type=int, default=0)                     # measurement-only
    parser.add_argument('--pe_null_ndirs', type=int, default=64)                   # measurement-only
    parser.add_argument('--pe_col_center', action='store_true', default=False)     # measurement-only; requires --pe_gate_ablate
    parser.add_argument('--pe_min_frames', type=int, default=900)      # PE-path routing threshold, frames @1fps
    # Measurement-only, not deployable: 'none' drops the chance reference entirely, 'term' keeps the
    # concept-level one and drops the per-frame one.
    parser.add_argument('--pe_gate_ablate', choices=['none', 'term'], default=None)
    parser.add_argument('--stash_step_letter_logits', action='store_true', default=False)  # log-only; reads no decision path

    # --- decode ---
    parser.add_argument('--enable_decode', action='store_true', default=False)
    parser.add_argument('--decode_agree_only', action='store_true', default=False)  # ablation-only

    # --- event_order ---
    parser.add_argument('--enable_event_order', action='store_true', default=False)
    parser.add_argument('--order_concentrate', action='store_true', default=False)
    # Costs one extra forward per ordering-intent row.
    parser.add_argument('--order_vlm_decompose', action='store_true', default=False)

    # --- recur_count ---
    parser.add_argument('--enable_recur_count', action='store_true', default=False)

    # Limits both indexing and evaluation to one MLVU category (e.g. 'count').
    parser.add_argument('--task_filter', type=str, default=None)

    # One video_name per line; when set, only those videos are processed.
    parser.add_argument('--video_filter_file', type=str, default=None)

    # Rewrite the per-rank checkpoint every N processed rows, plus always once after the loop.
    parser.add_argument('--checkpoint_every', type=int, default=1)

    # Nulls subtitles at the source (logic_rag.py); PE frame selection is unaffected.
    parser.add_argument('--no_subtitle', action='store_true', default=False)

    # Turns on the stack deployed for --task; explicit method flags still compose (resolved below).
    parser.add_argument('--logic', action='store_true', default=False)

    args = parser.parse_args()

    if args.logic:
        _compose(args)

    return args


def _compose(args):

    from utils import decode, event_order, pe_rag, recur_count

    for module in (pe_rag, decode, event_order, recur_count):
        for flag in module.DEPLOYED.get(args.task, ()):
            setattr(args, flag, True)
