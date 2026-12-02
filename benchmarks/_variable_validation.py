"""Token-weighted validation on held-out speeches with their original boundaries."""

import torch
from torch.nn import functional as F


@torch.no_grad()
def heldout_speech_loss(session, corpus):
    """Use the benchmark's native evaluation model and ignore right padding."""
    if not corpus.validation_valid_tokens:
        raise ValueError("The held-out speeches contain no next-character targets")
    session.model.eval()
    losses = []
    for inputs, targets in corpus.validation_batches(session.device):
        with session.autocast():
            logits = session.forward(inputs)
            losses.append(F.cross_entropy(logits.flatten(0, 1).float(), targets.reshape(-1),
                                          reduction="sum", ignore_index=-100))
    return torch.stack(losses).cpu().double().sum().item() / corpus.validation_valid_tokens
