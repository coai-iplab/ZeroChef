"""Evaluation of a temporal module on whole videos."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ..data.egoprocel import window_labels
from ..inference.temporal import restrict_probs
from ..models.heads import model_logits
from .metrics import METRIC_KEYS, all_metrics


@torch.no_grad()
def video_probs(model, feats: np.ndarray, text: torch.Tensor | None, scale: float,
                device: torch.device, chunk: int) -> np.ndarray:
    """Per-window class probabilities ``(W, C)`` over a whole video.

    Videos longer than ``chunk`` windows are processed in chunks of ``chunk`` windows with 50%
    overlap, and the probabilities of overlapping windows are averaged (the parallel mLSTM backend
    of xLSTM is quadratic in the sequence length and bound to its ``context_length``).
    ``text=None`` selects the linear head.
    """
    W = feats.shape[0]

    def probs(a: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(np.asarray(a, dtype=np.float32))[None].to(device)
        return model_logits(model, x, text, scale).softmax(-1)[0].cpu().numpy()

    if W <= chunk:
        return probs(feats)

    acc = cnt = None
    step = max(1, chunk // 2)
    starts = list(range(0, W - chunk + 1, step))
    if starts[-1] != W - chunk:
        starts.append(W - chunk)
    for s in starts:
        p = probs(feats[s:s + chunk])
        if acc is None:
            acc = np.zeros((W, p.shape[-1]), dtype=np.float64)
            cnt = np.zeros((W, 1), dtype=np.float64)
        acc[s:s + chunk] += p
        cnt[s:s + chunk] += 1
    return (acc / cnt).astype(np.float32)


def evaluate_videos(model, videos: list[str], segments: dict, feats_dir: str | Path,
                    text: torch.Tensor | None, scale: float, device: torch.device, win: dict,
                    chunk: int, decoders: dict, cols_of: dict[str, list[int]] | None = None
                    ) -> dict[str, dict[str, dict[str, dict]]]:
    """Metrics of every video, for every decoder, from a single forward pass per video.

    ``decoders`` maps a name to a function ``probs -> labels``. With ``cols_of`` (video ->
    columns of its subset), every video is also decoded on its restricted vocabulary: the
    probabilities of those columns, renormalised.

    Returns ``{"full": {decoder: {video: metrics}}, "restricted": {...}}``; ``restricted`` is
    empty without ``cols_of``.
    """
    model.eval()
    out: dict = {"full": {n: {} for n in decoders}, "restricted": {}}
    if cols_of is not None:
        out["restricted"] = {n: {} for n in decoders}
    for v in videos:
        f = np.load(Path(feats_dir) / f"{v}.npy", mmap_mode="r")
        probs = video_probs(model, f, text, scale, device, chunk)
        gt = window_labels(segments[v], len(probs), **win)
        for name, fn in decoders.items():
            out["full"][name][v] = all_metrics(fn(probs), gt)
        if cols_of is not None:
            cols = np.asarray(cols_of[v])
            p = restrict_probs(probs, cols)
            for name, fn in decoders.items():
                # decoded labels index ``cols``: map them back to the full vocabulary
                out["restricted"][name][v] = all_metrics(cols[np.asarray(fn(p))], gt)
    return out


def mean_metrics(per_video: dict[str, dict]) -> dict[str, float]:
    """Mean of each metric over videos."""
    if not per_video:
        return {}
    keys = [k for k in next(iter(per_video.values())) if k in METRIC_KEYS or k == "seg_ratio"]
    return {k: float(np.mean([m[k] for m in per_video.values()])) for k in keys}
