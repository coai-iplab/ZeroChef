"""Files of key-step text embeddings.

One ``.npz`` file holds a vocabulary: the class names, background first, their embeddings (one
L2-normalised row per class) and the logit scale stored in the EgoVideo checkpoint::

    classes      (C,)    str
    embeds       (C, d)  float32
    logit_scale  ()      float

Files written by earlier versions of the code store the same arrays under ``union/classes`` and
``union/embeds``; both forms are read.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def load_text_embeddings(path: str | Path) -> tuple[list[str], np.ndarray, float]:
    """``(classes, embeds, logit_scale)`` from a vocabulary file."""
    z = np.load(path, allow_pickle=True)
    if "embeds" in z.files:
        classes, embeds = z["classes"], z["embeds"]
    else:
        classes, embeds = z["union/classes"], z["union/embeds"]
    return [str(c) for c in classes], np.asarray(embeds, dtype=np.float32), float(z["logit_scale"])


def save_text_embeddings(path: str | Path, classes: list[str], embeds: np.ndarray,
                         logit_scale: float) -> None:
    """Write a vocabulary file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, classes=np.array(classes), embeds=np.asarray(embeds, dtype=np.float32),
             logit_scale=np.float32(logit_scale))
