"""Cross-modal event localization: ground each event to a timestamp via the Perception Encoder.

Single-frame top-1 is deliberate — averaging/smoothing the relevance curve blurs the peak and localizes
worse.

Also returns `esim`, the maximum pairwise cosine between the events' chosen frame embeddings (event
distinctiveness: high esim means the events look alike).
"""
import torch
from utils.pe_rag.index import video_frame_embeddings
from utils.pe_rag.encoder import embed_text


def localize_events(video_name, raw_frames, events, model_id="PE-Core-L14-336", stride=2,
                    return_dists=False):
    """-> (positions {event_id: timestamp}, esim float); with return_dists also
    {event_id: localization distribution over the time-ordered frame rows} — softmax of the event's
    z-scored relevance profile.

    positions holds only events with at least one frame (always all events for top-1, but kept general).
    """
    emb, idx = video_frame_embeddings(video_name, raw_frames, stride=stride, model_id=model_id)
    idx_list = idx.tolist() if hasattr(idx, "tolist") else list(idx)
    event_ids = sorted(events)
    text_emb = embed_text([events[e] for e in event_ids], model_id=model_id)   # [N, D]
    sims = text_emb @ emb.T                                                    # [N, F]
    positions, chosen_rows = {}, []
    for i, e in enumerate(event_ids):
        j = int(sims[i].argmax())
        positions[e] = int(idx_list[j])
        chosen_rows.append(emb[j])
    if len(chosen_rows) >= 2:
        E = torch.stack(chosen_rows)                                           # PE embeddings are L2-normalized
        pair = E @ E.T
        n = len(chosen_rows)
        esim = max(float(pair[a, b]) for a in range(n) for b in range(a + 1, n))
    else:
        esim = 1.0
    if return_dists:
        dists = {e: torch.softmax((sims[i].float() - sims[i].float().mean()) / (sims[i].float().std() + 1e-6), dim=-1)
                 for i, e in enumerate(event_ids)}
        return positions, esim, dists
    return positions, esim
