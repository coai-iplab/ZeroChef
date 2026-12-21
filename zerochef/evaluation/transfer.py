"""Evaluation without training on the target subset: zero-shot transfer (LODO) and cosine-match.

Both test every video of a subset, with the subset's own vocabulary, and average over videos.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ..data.egoprocel import get_subset, window_labels
from ..data.text_embeddings import load_text_embeddings
from ..inference.temporal import make_decoder
from ..training.checkpoint import load_checkpoint
from .evaluate import video_probs
from .metrics import all_metrics


def _vocabularies(texts: dict[str, str | Path], classes: list[str]) -> dict[str, tuple[np.ndarray, float]]:
    out = {}
    for name, path in texts.items():
        cls, emb, scale = load_text_embeddings(path)
        if cls != classes:
            raise ValueError(f"{path}: classes differ from the annotations of the subset")
        out[name] = (emb, scale)
    return out


def zero_shot(checkpoint: str | Path, subset: str, ann_root: str | Path,
              features_dir: str | Path, texts: dict[str, str | Path],
              filters=("none", "mode_causal"), kernel: int = 5,
              device: torch.device | str | None = None) -> dict:
    """Test a trained model on every video of ``subset``, with the subset's vocabulary.

    ``texts`` maps a name (``"original"``, ``"rephrased1"``, ...) to a vocabulary file of the
    subset. Windows are labelled with the geometry stored in the checkpoint.
    """
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    s = get_subset(subset)
    d = s.loader(Path(ann_root) / s.folder)
    ck = load_checkpoint(checkpoint, device)
    model, scale, win, chunk = ck["model"], ck["logit_scale"], ck["window"], ck["seq_len"]
    vocab = {name: torch.from_numpy(emb).to(device)
             for name, (emb, _) in _vocabularies(texts, d["classes"]).items()}
    decoders = {f: make_decoder(f, kernel) for f in filters}

    feat_dir = Path(features_dir)
    records = []
    for v, segs in d["videos"].items():
        f = feat_dir / f"{v}.npy"
        if not f.exists():
            continue
        feats = np.load(f, mmap_mode="r")
        for name, text in vocab.items():
            probs = video_probs(model, feats, text, scale, device, chunk)
            gt = window_labels(segs, probs.shape[0], **win)
            for filt, fn in decoders.items():
                records.append({"fold": None, "video": v, "recipe": d["recipe"][v],
                                "subset": s.union_key, "text": name, "vocab": "full",
                                "filter": filt, **all_metrics(fn(probs), gt)})
    return {"kind": "videos", "subset": s.key, "classes": d["classes"],
            "checkpoint": str(checkpoint), "records": records}


def window_probs(feats: np.ndarray, text: np.ndarray, scale: float) -> np.ndarray:
    """Softmax of the scaled cosine similarities between raw features ``(W, D)`` and class
    embeddings ``(C, D)``, shape ``(W, C)``."""
    def l2(x):
        return x / np.linalg.norm(x, axis=-1, keepdims=True)
    logits = scale * (l2(feats.astype(np.float32)) @ l2(text.astype(np.float32)).T)
    logits -= logits.max(-1, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(-1, keepdims=True)


def cosine_match(subset: str, ann_root: str | Path, features_dir: str | Path,
                 text: str | Path, filters=("none", "mode_causal"), kernel: int = 5,
                 label_at: str = "end") -> dict:
    """Training-free baseline: every frame feature takes the class whose text embedding is the
    most similar, background included, with no temporal context."""
    s = get_subset(subset)
    d = s.loader(Path(ann_root) / s.folder)
    classes, emb, scale = load_text_embeddings(text)
    if classes != d["classes"]:
        raise ValueError(f"{text}: classes differ from the annotations of {s.key}")
    decoders = {f: make_decoder(f, kernel) for f in filters}
    win = dict(num_frames=4, stride=1, frame_sample=s.frame_sample, fps=d.get("fps", 24),
               label_at=label_at)
    feat_dir = Path(features_dir)
    records = []
    for v in sorted(d["videos"]):
        f = feat_dir / f"{v}.npy"
        if not f.exists():
            continue
        probs = window_probs(np.load(f), emb, scale)
        gt = window_labels(d["videos"][v], probs.shape[0], **win)
        for filt, fn in decoders.items():
            records.append({"fold": None, "video": v, "recipe": d["recipe"][v],
                            "subset": s.union_key, "text": "original", "vocab": "full",
                            "filter": filt, **all_metrics(fn(probs), gt)})
    return {"kind": "videos", "subset": s.key, "classes": d["classes"], "records": records}
