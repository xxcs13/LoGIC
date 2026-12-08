"""Perception Encoder (PE-Core) loading + cross-modal embedding (text / frames).

PE text context_length is 32 tokens: use concise per-candidate query terms, not full prompts.
"""
from __future__ import annotations

import torch

_PE = {}


def get_pe(model_id: str = "PE-Core-L14-336", device: str = "cuda"):
    if model_id not in _PE:
        import os
        import core.vision_encoder.pe as pe
        import core.vision_encoder.transforms as transforms
        model = pe.CLIP.from_config(model_id, pretrained=True).to(device).eval()
        preprocess = transforms.get_image_transform(model.image_size)
        tokenizer = transforms.get_text_tokenizer(model.context_length)
        if os.environ.get("PE_TEXT_ONLY"):
            # Drops the vision tower; embed_frames then requires a prebuilt index (script/build_pe_index.py).
            model.visual = None
            torch.cuda.empty_cache()
        _PE[model_id] = (model, preprocess, tokenizer)
    return _PE[model_id]


def _frame_to_pil(frame):
    """frame: torch [C,H,W] or numpy [H,W,C]/[C,H,W], uint8/float -> PIL RGB."""
    import numpy as np
    from PIL import Image
    if isinstance(frame, np.ndarray):
        f = frame
        if f.ndim == 3 and f.shape[-1] in (1, 3, 4):
            pass                                           # already HWC
        elif f.ndim == 3 and f.shape[0] in (1, 3, 4):
            f = f.transpose(1, 2, 0)                       # CHW -> HWC
        if f.dtype != np.uint8:
            f = (f * 255).clip(0, 255).astype(np.uint8) if float(f.max()) <= 1.0 else f.clip(0, 255).astype(np.uint8)
        return Image.fromarray(f).convert("RGB")
    f = frame.detach().cpu()
    if f.dtype != torch.uint8:
        f = (f * 255).clamp(0, 255).to(torch.uint8) if float(f.max()) <= 1.0 else f.clamp(0, 255).to(torch.uint8)
    return Image.fromarray(f.permute(1, 2, 0).numpy()).convert("RGB")


@torch.no_grad()
def embed_text(strings, model_id: str = "PE-Core-L14-336", device: str = "cuda"):
    """[M,D] L2-normalized PE text embeddings. PE tokenizer truncates to context_length (32)."""
    if not strings:
        return torch.empty(0)
    model, _, tokenizer = get_pe(model_id, device)
    tok = tokenizer(list(strings)).to(device)
    with torch.autocast(device):
        e = model.encode_text(tok)
    return torch.nn.functional.normalize(e.float(), dim=-1).cpu()


@torch.no_grad()
def embed_frames(frames, model_id: str = "PE-Core-L14-336", device: str = "cuda", batch_size: int = None):
    """[T,D] L2-normalized PE frame embeddings for a [T,C,H,W] tensor (batched, preprocessed).
    batch_size defaults to $PE_EMBED_BS or 128."""
    import os
    if batch_size is None:
        batch_size = int(os.environ.get("PE_EMBED_BS", 128))
    model, preprocess, _ = get_pe(model_id, device)
    if model.visual is None:
        raise RuntimeError("PE_TEXT_ONLY=1: frame embeddings must be prebuilt via "
                           "script/build_pe_index.py (cache miss for this video)")
    n = len(frames)
    if n == 0:
        return torch.empty(0)
    out = []
    for i in range(0, n, batch_size):
        batch = torch.stack([preprocess(_frame_to_pil(frames[j])) for j in range(i, min(i + batch_size, n))]).to(device)
        with torch.autocast(device):
            e = model.encode_image(batch)
        out.append(torch.nn.functional.normalize(e.float(), dim=-1).cpu())
    return torch.cat(out, 0)
