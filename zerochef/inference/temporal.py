"""Post-processing: from per-window class probabilities to per-window labels.

The predicted label of a window is the class with the highest probability; the background is a
class like the others, so no separate rule decides it. An optional filter then removes isolated
label changes. The paper compares *no filter* (``"none"``) with the causal mode filter
(``"mode_causal"``), which outputs the most frequent label over the current and the four
preceding windows.

Filters are named by a string; several can be chained with ``+``:

* ``none``: plain argmax.
* ``mode`` / ``mode_causal``: majority vote over the labels of a centred / causal window.
* ``mean`` / ``mean_causal``: moving average of the probabilities, before the argmax.
* ``logit_mean`` / ``logit_mean_causal``: moving average of the logits, before the argmax.

Only the ``*_causal`` filters are online: the centred ones look ``kernel // 2`` windows ahead.
"""
from __future__ import annotations

import numpy as np

#: Filters accepted by :func:`decode`, alone or chained with ``+``.
FILTERS = ("none", "mode", "mode_causal", "mean", "mean_causal", "logit_mean", "logit_mean_causal")
#: The filter of the paper.
PAPER_FILTER = "mode_causal"


def restrict_probs(probs: np.ndarray, cols) -> np.ndarray:
    """Keep the columns ``cols`` of ``probs`` and renormalise them, shape ``(W, len(cols))``.

    This is the restricted vocabulary of the generalist: the video is classified among the
    key-steps of its subset plus the background. The labels decoded from the result are indices
    into ``cols``; map them back with ``np.asarray(cols)[labels]``.
    """
    p = probs[:, np.asarray(cols)]
    return p / p.sum(-1, keepdims=True)


def smooth(labels: np.ndarray, kernel: int = 5, causal: bool = False) -> np.ndarray:
    """Mode (majority) filter over a sliding window of ``kernel`` labels.

    Centred: window ``i`` covers ``i - kernel//2 .. i + kernel//2``. Causal: ``i - kernel + 1 .. i``,
    the past only. Ties go to the smallest label.
    """
    if kernel <= 1:
        return labels.copy()
    half, W, out = kernel // 2, len(labels), labels.copy()
    for i in range(W):
        if causal:
            a, b = max(0, i - kernel + 1), i + 1
        else:
            a, b = max(0, i - half), min(W, i + half + 1)
        vals, counts = np.unique(labels[a:b], return_counts=True)
        out[i] = vals[counts.argmax()]
    return out


def smooth_probs(probs: np.ndarray, kernel: int = 5, how: str = "logit_mean",
                 causal: bool = False) -> np.ndarray:
    """Moving average of the probabilities (``how="mean"``) or of the logits
    (``how="logit_mean"``), shape ``(W, C)``.

    The mean of the logits is obtained from the log-probabilities: they differ from the logits by
    a per-window constant, which the final softmax cancels.
    """
    if kernel <= 1:
        return probs
    x = np.log(np.maximum(probs, 1e-12)) if how == "logit_mean" else probs
    half = kernel // 2
    ker = np.ones(kernel if causal else 2 * half + 1, dtype=np.float64)
    pad_width = ((kernel - 1, 0), (0, 0)) if causal else ((half, half), (0, 0))
    pad = np.pad(x.astype(np.float64), pad_width, mode="edge")
    acc = np.apply_along_axis(lambda c: np.convolve(c, ker, mode="valid"), 0, pad)
    acc /= ker.sum()
    if how == "logit_mean":
        acc -= acc.max(-1, keepdims=True)
        e = np.exp(acc)
        return e / e.sum(-1, keepdims=True)
    return acc / acc.sum(-1, keepdims=True)


def decode(probs: np.ndarray, filter: str = PAPER_FILTER, kernel: int = 5) -> np.ndarray:
    """Per-window probabilities ``(W, C)`` to per-window labels ``(W,)``."""
    parts = [q for q in (filter or "none").split("+") if q]
    unknown = [q for q in parts if q not in FILTERS]
    if unknown:
        raise ValueError(f"unknown filter {unknown}; expected {FILTERS}, possibly joined with '+'")
    for q in parts:                       # filters on probabilities, before the argmax
        if q in ("mean", "logit_mean", "mean_causal", "logit_mean_causal"):
            probs = smooth_probs(probs, kernel, q.removesuffix("_causal"),
                                 causal=q.endswith("_causal"))
    labels = probs.argmax(-1).astype(np.int64)
    for q in parts:                       # filters on labels, after the argmax
        if q in ("mode", "mode_causal"):
            labels = smooth(labels, kernel, causal=q == "mode_causal")
    return labels


def make_decoder(filter: str = PAPER_FILTER, kernel: int = 5):
    """A function ``probs -> labels`` that applies :func:`decode` with fixed arguments."""
    return lambda probs: decode(probs, filter, kernel)
