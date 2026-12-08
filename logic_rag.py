import torch
import os
import gc
import json
import datetime
from tqdm import tqdm
from itertools import chain
from utils.data import EvalDatasetMLVU, EvalDatasetVideoMME, EvalDatasetLongVideoBench, get_subtitles
from utils.logic import Logic
from torch import distributed as dist
from utils.config import get_args

# glibc retains freed pages in per-thread arenas, so RSS climbs across long-video rows until the
# OOM-killer fires; malloc_trim(0) returns that heap to the OS.
import ctypes
try:
    _libc = ctypes.CDLL("libc.so.6")
    _libc.malloc_trim.argtypes = [ctypes.c_size_t]
    def _malloc_trim():
        try:
            _libc.malloc_trim(0)
        except Exception:
            pass
except Exception:
    def _malloc_trim():
        pass


def partition_video_groups(groups, world_size):
    """Longest-processing-time partition of ``(video_name, key)`` groups into ``world_size`` bins,
    ``key`` being the balancing weight. Deterministic: sorted by key desc then video_name asc, each
    placed in the lightest bin, ties to the lowest rank index."""
    bins = [[] for _ in range(world_size)]
    loads = [0] * world_size
    ordered = sorted(groups, key=lambda g: (-g[1], g[0]))
    for name, key in ordered:
        target = min(range(world_size), key=lambda r: (loads[r], r))
        bins[target].append((name, key))
        loads[target] += key
    return bins


def row_key(row):
    """Row identity for resume, checkpointing and scorer dedup: the dataset row index. Content-agnostic,
    so no row is ever skipped for resembling another."""
    return row.get("row_idx")


args = get_args()
if getattr(args, "enable_event_order", False):
    # Requests the answer step's letter logits; the read does not change the forward's prediction.
    args._need_margin = True
dist.init_process_group(backend="nccl", timeout=datetime.timedelta(hours=8))
torch.distributed.barrier()
local_rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local_rank)
world_size = torch.distributed.get_world_size()
world_rank = torch.distributed.get_rank()
checkpoint_dir = os.path.join(f"{args.output_path}/{args.model_name}/{args.task}")
os.makedirs(checkpoint_dir, exist_ok=True)
checkpoint_file = os.path.join(checkpoint_dir, f"cuda:{world_rank}.json")

logic = Logic(args)

processed_identifiers = set()
output = []
if os.path.exists(checkpoint_file):
    with open(checkpoint_file, 'r') as f:
        checkpoint_data = json.load(f)
        output = checkpoint_data.get('output', [])
        for item in output:
            if item.get('row_idx') is not None:
                processed_identifiers.add(row_key(item))
    print(f"Rank {world_rank}: Resuming with {len(output)} already processed question-video pairs.")

if args.task == "mlvu":
    dataset = EvalDatasetMLVU(data_path=args.data_path)
elif args.task == "videomme":
    dataset = EvalDatasetVideoMME(data_path=args.data_path)
elif args.task == "lvb":
    dataset = EvalDatasetLongVideoBench(data_path=args.data_path)

allowed_videos = None
if args.video_filter_file:
    with open(args.video_filter_file) as _f:
        allowed_videos = {line.strip() for line in _f if line.strip()}
    print(f"Rank {world_rank}: video allowlist active, {len(allowed_videos)} videos.")

# Group rows by video so each video is decoded once. Static filters are applied here so a fully
# filtered video contributes no group; resume and missing-file skips stay in the loop below.
groups_map = {}
for _row_idx, line in enumerate(dataset):
    line["row_idx"] = _row_idx          # assigned before any filter, so the identity is stable
    if args.task_filter and line.get("task_type", None) != args.task_filter:
        continue
    if allowed_videos is not None and line.get("video_name", None) not in allowed_videos:
        continue
    groups_map.setdefault(line.get("video_name", None), []).append(line)

# Balancing key = on-disk size (deterministic, pre-decode); a missing file gives key 0 and the group
# is still assigned.
group_keys = []
for _video_name, _rows in groups_map.items():
    try:
        _key = os.path.getsize(_rows[0].get("video_path", None))
    except OSError:
        _key = 0
    group_keys.append((_video_name, _key))

# Every rank runs the same deterministic LPT partition and keeps only its own bin.
my_bin = partition_video_groups(group_keys, world_size)[world_rank]
my_rows_total = sum(len(groups_map[_name]) for _name, _ in my_bin)

torch.distributed.barrier()
pbar = tqdm(total=my_rows_total, desc=f"Rank {world_rank} Processing Videos")

for video_name, _ in my_bin:
    rows = groups_map[video_name]

    # Resume fast-path: skip the decode when every question of this video is already checkpointed.
    if all(row_key(r) in processed_identifiers for r in rows):
        pbar.update(len(rows))
        continue

    video_path = rows[0].get("video_path", None)
    if not os.path.exists(video_path):
        print(video_path)
        pbar.update(len(rows))
        continue
    # Decode the video ONCE for the whole group; every row below reuses these frames.
    try:
        raw_video, _, _, frame_idx, fps, video_inputs, size_list = logic.load_video(video_path, args)
        n_frames = len(video_inputs[0]) if video_inputs is not None else len(raw_video)
        use_pe = getattr(args, "enable_pe_retrieve", False) and n_frames >= args.pe_min_frames
        if "llava_video" in args.model_name:
            # Defers per-frame preprocessing to feed time inside mllm_response, so the operator paths
            # index RAW frames and only the fed frames get preprocessed. Wrap as a sliceable tensor.
            video_inputs = [torch.from_numpy(raw_video)]
        if type(video_inputs) is not list:
            video_inputs = [video_inputs]
    except Exception as e:
        print(f"[warn] video-load: {type(e).__name__}: {e}", flush=True)
        pbar.update(len(rows))
        continue

    # Canonical raw-frame sequence for the PE/operator paths (qwenvl wraps it in a list).
    model_raw = raw_video[0] if "qwenvl" in args.model_name else raw_video

    _group_subs = {}      # per-video subtitle memo

    for line in rows:
        answer = line.get("answer", None)
        prompt = line.get("prompt", None)
        question = line.get("question", None)
        task_type = line.get("task_type", None)
        candidates = line.get("candidates", None)
        subtitle_path = line.get("subtitle", None)
        duration = line.get("duration", None)

        current_identifier = row_key(line)
        if current_identifier in processed_identifiers:
            pbar.update(1)
            continue

        # Nulled at the source so every consumer takes its existing no-subtitle branch.
        if getattr(args, "no_subtitle", False):
            subtitles = None
        else:
            if subtitle_path not in _group_subs:
                _group_subs[subtitle_path] = get_subtitles(subtitle_path, data=line)
            subtitles = _group_subs[subtitle_path]

        # llm_info feeds only the PE path's default query terms, so the forward is skipped off-PE.
        llm_info = logic.extract_keywords(question, candidates) if use_pe else None
        _oc_pred, _oc_fired = None, False
        if not use_pe and getattr(args, "order_concentrate", False):
            # Falls through when the events do not parse.
            _oc_pred, _oc_fired = logic.order_concentrate_predict(line, model_raw, fps, subtitles, llm_info)
        if use_pe:
            pred = logic.pe_predict(line, model_raw, fps, subtitles, llm_info)
        elif _oc_fired:
            pred = _oc_pred
        else:
            pred = logic.holistic_predict(video_inputs, raw_video, size_list, subtitles, prompt, line, fps)

        # Pre-operator answer and the operator that overrode it; last writer wins.
        pred_holistic = pred
        override_by = None

        if getattr(args, "enable_event_order", False):
            _pred_in = pred
            pred = logic.order_predict(line, model_raw, fps, pred, llm_info)
            if pred != _pred_in:
                override_by = "event_order"

        if getattr(args, "enable_recur_count", False):
            _pred_in = pred
            pred = logic.recur_count_predict(line, model_raw, fps, pred, llm_info)
            if pred != _pred_in:
                override_by = "recur_count"


        out_row = {
                "row_idx": line["row_idx"],
                "question": question,
                "candidates": candidates,
                "task_type": duration if args.task == "videomme" else task_type,
                "video_name": video_name,
                "duration": len(video_inputs[0]),
                "domain": line.get("domain", None),
                "sub_category": line.get("sub_category", None),
                "video_id": line.get("video_id", None),
                "info": llm_info,
                "pred": pred,
                "answer": answer,
            }
        if getattr(args, "enable_decode", False):
            # Pre-override answer (None where decode did not run) and the deployment letter logits.
            out_row["pred_base"] = getattr(logic, "_decode_base_pred", None)
            out_row["z_full"] = getattr(logic, "_decode_zfull", None)
            out_row["z_prior"] = getattr(logic, "_decode_zprior", None)
            out_row["letters"] = line.get("letters")   # logit ordering
        if getattr(args, "enable_event_order", False) or getattr(args, "enable_recur_count", False):
            out_row["pred_holistic"] = pred_holistic
            out_row["override_by"] = override_by
        if getattr(args, "enable_pe_retrieve", False):
            out_row["pe_diag"] = getattr(logic, "_pe_diag", None)
        if getattr(args, "stash_step_letter_logits", False):
            # log-only
            out_row["step_letter_logits"] = getattr(logic, "_step_letter_logits", None)
        output.append(out_row)

        processed_identifiers.add(current_identifier)
        if len(output) % args.checkpoint_every == 0:   # default 1 = write every row
            with open(checkpoint_file, 'w') as f:
                json.dump({'output': output, 'processed_identifiers': list(processed_identifiers)}, f)

        print(f"Rank {world_rank} Output for {video_name[:8]}... - {question[:20]}...: {output[-1]['pred']}, answer: {answer}", flush=True)
        pbar.update(1)

    # One video was resident, so free it once per group rather than per row.
    del raw_video, model_raw, video_inputs, size_list
    logic._uniform_clip_cache = None
    gc.collect()
    torch.cuda.empty_cache()
    _malloc_trim()

# Final write; covers the tail rows when --checkpoint_every > 1.
with open(checkpoint_file, 'w') as f:
    json.dump({'output': output, 'processed_identifiers': list(processed_identifiers)}, f)

dist.barrier()
    
final_output = [None] * world_size
dist.all_gather_object(
    final_output,
    output,
)
all_output = list(chain(*final_output))

# Scorer dedup: cross-rank re-processing would double-score rows. Keep-first on row_key.
_seen_keys = set()
_deduped = []
for item in all_output:
    _k = row_key(item)
    if _k in _seen_keys:
        continue
    _seen_keys.add(_k)
    _deduped.append(item)
all_output = _deduped

global_rank = dist.get_rank()
if global_rank == 0:
    output_filename = os.path.join(checkpoint_dir, f"output.json")
    with open(output_filename, "w") as f:
        json.dump(all_output, f)
    
    result = {}
    task_types = set([item['task_type'] for item in all_output])
    for task_type in task_types:
        task_type_output = [item for item in all_output if item['task_type'] == task_type]
        accuracy = sum(1 for item in task_type_output if item['answer'] in item['pred'] or item['pred'] in item['answer']) / len(task_type_output)
        result[task_type] = accuracy
    result["overall"] = sum(1 for item in all_output if item['answer'] in item['pred'] or item['pred'] in item['answer']) / len(all_output)
    print(result)
    
    result_filename = os.path.join(checkpoint_dir, f"result.json")
    with open(result_filename, "w") as f:
        json.dump(result, f)

    for rank_idx in range(world_size):
        rank_checkpoint_file = os.path.join(checkpoint_dir, f"cuda:{rank_idx}.json")
        if os.path.exists(rank_checkpoint_file):
            os.remove(rank_checkpoint_file)
