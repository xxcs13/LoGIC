"""Build the PE frame-embedding index for a video set with no VLM loaded (encoder-only pass), for
encoders too large to be co-resident with a 7B host. Writes `graphs/pe_index/<model>/<video>.pt`."""
import os, sys, gc, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

P = argparse.ArgumentParser()
P.add_argument("--pe_model", type=str, default="PE-Core-G14-448")
P.add_argument("--stride", type=int, default=2)
P.add_argument("--sets", type=str, default="vmme_long,mlvu_long")
P.add_argument("--limit", type=int, default=0)
# Optional explicit list (one video name per line) — overrides --sets; fills index gaps directly.
P.add_argument("--videos_file", type=str, default=None)
pa = P.parse_args()

sys.argv = ["e", "--task", "videomme", "--model_name", "qwenvl25_7b"]
from utils.config import get_args
args = get_args()

import torch
from utils.data import EvalDatasetVideoMME, EvalDatasetMLVU
from models.utils import fetch_video
from utils.pe_rag.index import video_frame_embeddings

PE_INDEX = os.path.join("graphs/pe_index", pa.pe_model)


def video_list():
    vids = {}
    if pa.videos_file:
        want = {l.strip() for l in open(pa.videos_file) if l.strip()}
        for l in EvalDatasetVideoMME(data_path="./data/VideoMME"):
            if l["video_name"] in want:
                vids.setdefault(l["video_name"], l["video_path"])
        for l in EvalDatasetMLVU(data_path="./data/MLVU/MLVU").data:
            if l["video_name"] in want:
                vids.setdefault(l["video_name"], l["video_path"])
        return sorted(vids.items())
    if "vmme_long" in pa.sets:
        for l in EvalDatasetVideoMME(data_path="./data/videomme"):
            if l.get("duration") == "long":
                vids.setdefault(l["video_name"], l["video_path"])
    if "mlvu_long" in pa.sets:
        mb = json.load(open("eval/baseline/qwenvl25_7b/mlvu/output.json"))
        long_names = {b["video_name"] for b in mb if b.get("duration", 0) >= 1280}
        for l in EvalDatasetMLVU(data_path="./data/mlvu/MLVU").data:
            if l["video_name"] in long_names:
                vids.setdefault(l["video_name"], l["video_path"])
    return sorted(vids.items())


def main():
    vids = video_list()
    if pa.limit:
        vids = vids[:pa.limit]
    todo = [(n, p) for n, p in vids
            if not os.path.exists(os.path.join(PE_INDEX, n.split(".")[0] + ".pt"))]
    print(f"=== build {pa.pe_model} index: {len(vids)} videos, {len(todo)} to embed ===", flush=True)
    for i, (name, path) in enumerate(todo):
        if not os.path.exists(path):
            print(f"  missing video file: {name}", flush=True)
            continue
        t0 = time.time()
        try:
            raw, _, _ = fetch_video({"video": path, "fps": args.fps}, resize=False)
            emb, _ = video_frame_embeddings(name, raw, stride=pa.stride, model_id=pa.pe_model)
            print(f"  [{i+1}/{len(todo)}] {name[:24]:24} {len(raw)}f -> {tuple(emb.shape)} {time.time()-t0:.0f}s", flush=True)
            del raw, emb
        except Exception as e:
            print(f"  err {name[:24]}: {str(e)[:90]}", flush=True)
        gc.collect(); torch.cuda.empty_cache()
    print("done.", flush=True)


if __name__ == "__main__":
    main()
