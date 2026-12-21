"""Training loss: cross-entropy over the windows of a crop."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ..models.heads import contrastive_logits, head_logits, model_logits  # noqa: F401


def smoothness_loss(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Truncated mean squared error between the log-probabilities of consecutive windows
    (gradient through the current window only). Not used in the paper (``smooth_lambda=0``)."""
    logp = F.log_softmax(logits, dim=-1)
    d2 = torch.clamp((logp[:, 1:] - logp[:, :-1].detach()) ** 2, max=16.0)
    tm = mask[:, 1:] & mask[:, :-1]
    if not tm.any():
        return logits.new_zeros(())
    return d2.mean(-1)[tm].mean()


def training_loss(logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor,
                  class_weight: torch.Tensor, smooth_lambda: float = 0.0) -> torch.Tensor:
    """Cross-entropy over the valid windows, plus ``smooth_lambda`` times the smoothness term."""
    ce = F.cross_entropy(logits[mask], y[mask], weight=class_weight)
    return ce + smooth_lambda * smoothness_loss(logits, mask)
