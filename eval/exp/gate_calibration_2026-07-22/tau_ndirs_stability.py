"""tau estimate stability vs number of random null directions (0-GPU).

The deployed chance-null averages D_k over 64 random directions. If 64 were a
load-bearing tuned constant, tau would shift materially with the direction
count; if it is a converged Monte-Carlo estimate, tau is stable. Measured on
cached frame embeddings over 100 videos for n_dirs in {16, 32, 64, 128, 256}.
"""
import os, sys, json, random
sys.path.insert(0, "/share/mosaic"); os.chdir("/share/mosaic")
import torch

CACHE = "graphs/pe_index/PE-Core-L14-336"
K = 16
rng = random.Random(1)
files = sorted(os.listdir(CACHE)); rng.shuffle(files)
files = files[:100]

def tau(emb, n_dirs, seed=0):
    g = torch.Generator().manual_seed(seed)
    u = torch.randn(emb.shape[1], n_dirs, generator=g)
    u = u / u.norm(dim=0, keepdim=True)
    c = emb.float() @ u
    k = min(K, c.shape[0])
    return float((torch.topk(c, k, dim=0).values.mean(0) - c.mean(0)).mean())

rows = []
for f in files:
    emb = torch.load(os.path.join(CACHE, f))["emb"].float()
    t64 = tau(emb, 64)
    row = {"video": f, "tau64": t64}
    for n in (16, 32, 128, 256):
        row[f"rel_dev_{n}"] = abs(tau(emb, n) - t64) / max(t64, 1e-9)
    # seed sensitivity at 64
    row["rel_dev_seed"] = abs(tau(emb, 64, seed=1) - t64) / max(t64, 1e-9)
    rows.append(row)

out = {}
for key in ("rel_dev_16", "rel_dev_32", "rel_dev_128", "rel_dev_256", "rel_dev_seed"):
    xs = sorted(r[key] for r in rows)
    out[key] = {"mean": sum(xs)/len(xs), "median": xs[len(xs)//2], "p90": xs[(9*len(xs))//10]}
json.dump({"summary": out, "n_videos": len(rows)},
          open("/share/mosaic/eval/exp/gate_calibration_2026-07-22/tau_ndirs_stability.json", "w"), indent=1)
print(json.dumps(out, indent=1))
