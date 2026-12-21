"""Saving and loading trained temporal modules."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch

from ..models import build_model

#: Keys of ``window`` that describe the labelling geometry (the arguments of ``window_labels``).
GEOMETRY_KEYS = ("num_frames", "frame_sample", "stride", "fps", "label_at")


def save_checkpoint(path: str | Path, *, state_dict: dict, model_type: str, hidden: int,
                    n_layers: int, feat_dim: int, classes: list[str], window: dict,
                    seq_len: int, logit_scale: float, head: str, inference: dict,
                    model_kwargs: dict | None = None) -> None:
    """Save a temporal module with everything needed to rebuild and evaluate it.

    The file is written under a temporary name and then renamed, so a reader never sees it half
    written.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save({
        "state_dict": state_dict, "model_type": model_type, "hidden": hidden,
        "n_layers": n_layers, "feat_dim": feat_dim, "classes": list(classes),
        "window": {**window, "seq_len": seq_len}, "inference": inference,
        "logit_scale": logit_scale, "head": head, "model_kwargs": model_kwargs or {},
    }, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: str | Path, device: torch.device | str = "cpu",
                    seq_len: int | None = None) -> dict[str, Any]:
    """Load a checkpoint and rebuild its model (weights loaded, ``eval()`` mode).

    Returns the stored dictionary plus ``model``, ``seq_len`` and ``window`` reduced to the
    labelling geometry. ``seq_len`` overrides the stored one (it only matters for xLSTM).
    """
    ck = torch.load(path, map_location=device, weights_only=False)
    ck.setdefault("head", "text")
    ck.setdefault("n_layers", 2)
    n_out = ck["feat_dim"] if ck["head"] == "text" else len(ck["classes"])
    window = dict(ck["window"])
    ck["seq_len"] = window.pop("seq_len", 512)
    if window.get("label_end_frames") is not None:
        raise ValueError("checkpoints with label_end_frames are not supported")
    kwargs = dict(ck.get("model_kwargs") or {})
    if "use_app" in kwargs:                    # stored by ProTAS models
        kwargs["protas_app"] = kwargs.pop("use_app")
    kwargs.pop("causal", None)
    model = build_model(ck["model_type"], feat_dim=ck["feat_dim"], n_out=n_out,
                        hidden=ck["hidden"], n_layers=ck["n_layers"], dropout=0.0,
                        seq_len=seq_len or ck["seq_len"], **kwargs).to(device).eval()
    model.load_state_dict(ck["state_dict"])
    ck["model"] = model
    ck["window"] = {k: v for k, v in window.items() if k in GEOMETRY_KEYS}
    ck["window"].setdefault("label_at", "center")
    return ck
