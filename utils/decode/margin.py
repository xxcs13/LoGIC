"""Answer-step confidence: the option-letter top1-top2 probability margin.

``letter_logits`` is the first generated token's logits already restricted to the option-letter token ids.
"""
import torch


def letter_margin(letter_logits, letters):
    probs = torch.softmax(letter_logits, dim=-1)
    order = torch.argsort(probs, descending=True)
    return {
        "margin": float(probs[order[0]] - probs[order[1]]),
        "p": {letters[i]: float(probs[i]) for i in range(len(letters))},
        "argmax_letter": letters[int(order[0])],
    }
