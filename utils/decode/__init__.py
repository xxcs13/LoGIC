"""utils.decode — self-normalized prior-contrastive decode (flag-gated, training-free)."""
from .margin import letter_margin
from .selfnorm import selfnorm_decide

__all__ = [
    "letter_margin",
    "selfnorm_decide",
    "DEPLOYED",
]

# Tasks whose deployed stack includes this module, mapped to the flags it contributes there.
# A task absent from the table runs without this module.
DEPLOYED = {
    "videomme": ("enable_decode",),
    "mlvu":     ("enable_decode",),
    "lvb":      ("enable_decode",),
}
