"""Output heads.

Text head (open vocabulary): the logits of a window are the scaled cosine similarities between its
refined feature and the frozen class embeddings, ``z = s * T v / ||v||``. The gradient only
reaches the temporal module, so the vocabulary is an input of the model.

Linear head (closed vocabulary): the last layer of the temporal module has one output per class
and its outputs are the logits.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def contrastive_logits(emb: torch.Tensor, text: torch.Tensor, scale: float) -> torch.Tensor:
    """Video embeddings ``(B, T, D)`` and text ``(C, D)`` to logits ``(B, T, C)``."""
    return (F.normalize(emb, dim=-1) @ F.normalize(text, dim=-1).T) * scale


def head_logits(out: torch.Tensor, text: torch.Tensor | None, scale: float) -> torch.Tensor:
    """Logits ``(B, T, C)`` from the output of the temporal module.

    With ``text`` the output is a video embedding compared with the class embeddings (text head);
    with ``text=None`` the output already holds the logits (linear head).
    """
    if text is None:
        return out
    return contrastive_logits(out, text, scale)


def model_logits(model, x: torch.Tensor, text: torch.Tensor | None, scale: float) -> torch.Tensor:
    """Logits ``(B, T, C)`` of ``model`` on ``x``, for evaluation.

    Models that pass the predicted class embedding between stages (ProTAS) receive the text
    matrix first, since the vocabulary may differ from the one seen in training.
    """
    if getattr(model, "needs_text", False):
        model.set_text(text, scale)
    return head_logits(model(x), text, scale)
