"""PyTorch dataset of per-window EgoVideo features with key-step labels."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .egoprocel import FPS, window_labels


class VideoWindowDataset(Dataset):
    """One item is a sequence of ``seq_len`` consecutive windows of one video, with labels.

    In training the sequence starts at a random position; in evaluation it starts at 0. Videos
    shorter than ``seq_len`` are zero-padded, and ``mask`` marks the real windows.

    Returns ``(x, y, mask)`` with shapes ``(seq_len, feat_dim)``, ``(seq_len,)``, ``(seq_len,)``.
    """

    def __init__(self, videos: list[str], segments: dict, features_dir: str | Path,
                 num_frames: int, stride: int, frame_sample: int,
                 seq_len: int | None = 512, feat_dim: int = 512, train: bool = True,
                 fps: float = FPS, label_at: str = "end"):
        self.videos, self.segments = videos, segments
        self.dir = Path(features_dir)
        self.nf, self.stride, self.fs, self.fps = num_frames, stride, frame_sample, fps
        self.label_at = label_at
        self.seq_len, self.D, self.train = seq_len, feat_dim, train
        self._cache: dict[str, np.ndarray] = {}

    def _feats(self, v: str) -> np.ndarray:
        if v not in self._cache:
            self._cache[v] = np.load(self.dir / f"{v}.npy", mmap_mode="r")
        return self._cache[v]

    def __len__(self):
        return len(self.videos)

    def __getitem__(self, i):
        v = self.videos[i]
        f = self._feats(v)
        W = f.shape[0]
        y = window_labels(self.segments[v], W, self.nf, self.stride, self.fs, self.fps,
                          self.label_at)

        L = self.seq_len or W
        if W >= L:
            s = int(np.random.randint(0, W - L + 1)) if self.train else 0
            x, y = np.asarray(f[s:s + L], dtype=np.float32).copy(), y[s:s + L]
            mask = np.ones(L, dtype=bool)
        else:
            x = np.zeros((L, self.D), dtype=np.float32)
            x[:W] = np.asarray(f, dtype=np.float32)
            yy = np.zeros(L, dtype=np.int64)
            yy[:W] = y
            y = yy
            mask = np.zeros(L, dtype=bool)
            mask[:W] = True
        return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(mask)
