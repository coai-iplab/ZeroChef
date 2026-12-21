"""Temporal action segmentation metrics.

They take two label sequences of equal length (one label per window), integers in ``[0, C)``,
with ``bg_class = 0`` for the background. A segment is a maximal run of identical labels;
background runs are not segments, so the edit score and F1 score only the key-steps, whereas the
frame accuracy counts every window.

* :func:`frame_accuracy`: share of windows labelled correctly.
* :func:`edit_score`: 1 - Levenshtein distance between the sequences of segment labels,
  normalised by the longer sequence.
* :func:`f1_at_k`: F1 of the predicted segments matched at IoU >= threshold.
"""
from __future__ import annotations

import numpy as np

#: Metrics averaged in every result, in percent.
METRIC_KEYS = ["frame_acc", "edit", "f1@10", "f1@25", "f1@50"]


def frame_accuracy(pred_seq, target_seq) -> float:
    p, t = np.asarray(pred_seq), np.asarray(target_seq)
    if len(p) == 0:
        return 0.0
    return float((p == t).mean())


def get_segments(seq, bg_class: int = 0) -> list:
    """Label sequence to a list of segments ``(label, start, end)``, background excluded."""
    segments, i = [], 0
    seq = seq.tolist() if hasattr(seq, "tolist") else list(seq)
    while i < len(seq):
        label, j = seq[i], i
        while j < len(seq) and seq[j] == label:
            j += 1
        if label != bg_class:
            segments.append((label, i, j - 1))
        i = j
    return segments


def f1_at_k(pred_seq, target_seq, overlap_thresh: float, bg_class: int = 0) -> float:
    """Segmental F1: a predicted segment is a true positive if it overlaps a ground-truth
    segment of the same label, not matched yet, with IoU >= ``overlap_thresh``."""
    pred_segs = get_segments(pred_seq, bg_class)
    target_segs = get_segments(target_seq, bg_class)
    tp, used = 0, [False] * len(target_segs)

    for p_label, p_start, p_end in pred_segs:
        best_iou, best_idx = 0.0, -1
        for i, (t_label, t_start, t_end) in enumerate(target_segs):
            if used[i] or t_label != p_label:
                continue
            inter = max(0, min(p_end, t_end) - max(p_start, t_start) + 1)
            union = max(p_end, t_end) - min(p_start, t_start) + 1
            iou = inter / union
            if iou > best_iou:
                best_iou, best_idx = iou, i
        if best_iou >= overlap_thresh and best_idx >= 0:
            tp += 1
            used[best_idx] = True

    fp = len(pred_segs) - tp
    fn = len(target_segs) - tp
    pr = tp / (tp + fp + 1e-6)
    re = tp / (tp + fn + 1e-6)
    return 2 * pr * re / (pr + re + 1e-6)


def edit_score(pred_seq, target_seq, bg_class: int = 0) -> float:
    """1 - Levenshtein distance between the sequences of segments (not windows)."""
    pred_labels = [s[0] for s in get_segments(pred_seq, bg_class)]
    target_labels = [s[0] for s in get_segments(target_seq, bg_class)]
    n, m = len(pred_labels), len(target_labels)
    if n == 0 and m == 0:
        return 1.0
    if n == 0 or m == 0:
        return 0.0
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        new_dp = [i] + [0] * m
        for j in range(1, m + 1):
            if pred_labels[i - 1] == target_labels[j - 1]:
                new_dp[j] = dp[j - 1]
            else:
                new_dp[j] = 1 + min(dp[j], new_dp[j - 1], dp[j - 1])
        dp = new_dp
    return 1.0 - dp[m] / max(n, m)


def n_runs(seq) -> int:
    """Number of runs of identical labels, background runs included."""
    seq = np.asarray(seq)
    return int(1 + np.count_nonzero(np.diff(seq))) if len(seq) else 0


def all_metrics(pred_seq, target_seq, bg_class: int = 0) -> dict:
    """Every metric of :data:`METRIC_KEYS`, in percent, plus ``seg_ratio``: predicted runs per
    ground-truth run, background included (1 = as many segments as the ground truth)."""
    return {
        "frame_acc": 100 * frame_accuracy(pred_seq, target_seq),
        "edit": 100 * edit_score(pred_seq, target_seq, bg_class),
        "f1@10": 100 * f1_at_k(pred_seq, target_seq, 0.10, bg_class),
        "f1@25": 100 * f1_at_k(pred_seq, target_seq, 0.25, bg_class),
        "f1@50": 100 * f1_at_k(pred_seq, target_seq, 0.50, bg_class),
        "seg_ratio": n_runs(pred_seq) / max(1, n_runs(target_seq)),
    }
