"""utils.pe_rag — Perception-Encoder cross-modal retrieval subsystem (flag-gated)."""
from .encoder import get_pe, embed_text, embed_frames
from .index import video_frame_embeddings
from .frames import FrameSet

__all__ = [
    "get_pe", "embed_text", "embed_frames",
    "video_frame_embeddings",
    "FrameSet",
    "DEPLOYED",
]

# Tasks whose deployed stack includes this module, mapped to the flags it contributes there.
# A task absent from the table runs without this module.
DEPLOYED = {
    "videomme": ("enable_pe_retrieve", "pe_frame_null"),
    "mlvu":     ("enable_pe_retrieve", "pe_frame_null"),
    "lvb":      ("enable_pe_retrieve", "pe_frame_null"),
}
