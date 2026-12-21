"""EgoVideo encoders (Pei et al., 2024), frozen.

* :func:`encode_steps`: key-steps -> prompts -> text tower -> ``(C, 512)`` L2-normalised.
* :func:`extract_video_features`: sliding windows of 4 frames -> video tower -> ``(W, 512)``.

Both need the EgoVideo repository with :mod:`~zerochef.features.egovideo_patch` applied, its
checkpoint ``ckpt_4frames.pth``, and the environment described in the documentation
(EgoVideo's BERT code needs ``transformers`` 4.29).
"""
from __future__ import annotations

import os
import sys
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..prompts.builder import build_step_prompts
from .video_io import frames_ffmpeg

# EgoVideo preprocessing: ImageNet mean and std on the 0-255 scale, shortest side resized to 224,
# centre crop 224.
EGO_MEAN = (0.485 * 255, 0.456 * 255, 0.406 * 255)
EGO_STD = (0.229 * 255, 0.224 * 255, 0.225 * 255)
EGO_CROP = 224
#: exp(2.65926) = 1 / 0.07, the logit scale stored in the checkpoint
DEFAULT_LOGIT_SCALE = 14.2857


def load_egovideo(ckpt_path: str | Path, egovideo_root: str | Path | None = None,
                  num_frames: int = 4, device=None):
    """Load EgoVideo; returns ``(model, tokenizer, logit_scale)``.

    ``egovideo_root`` is the ``backbone`` folder of the patched EgoVideo repository (the folder
    that contains ``model/setup_model.py``); default ``$EGOVIDEO_ROOT``. On GPU the model runs in
    float16.
    """
    root = str(egovideo_root or os.environ.get("EGOVIDEO_ROOT", ""))
    if not root or not (Path(root) / "model" / "setup_model.py").exists():
        raise FileNotFoundError(f"EgoVideo not found in {root!r}: pass the 'backbone' folder of "
                                f"the patched repository (it contains model/setup_model.py)")
    if root not in sys.path:
        sys.path.insert(0, root)
    from model.setup_model import build_model                      # noqa: E402

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer = build_model(ckpt_path=str(ckpt_path), num_frames=num_frames)
    model = model.eval().to(device)
    if torch.device(device).type == "cuda":
        model = model.to(torch.float16)

    # `logit_scale` is in the checkpoint but not in the model class, so load_state_dict drops it.
    scale = DEFAULT_LOGIT_SCALE
    try:
        ck = torch.load(ckpt_path, map_location="cpu", mmap=True)
        for k in ("module.logit_scale", "logit_scale"):
            if k in ck:
                scale = float(torch.as_tensor(ck[k]).exp())
                break
        del ck
    except Exception as e:
        print(f"[egovideo] default logit_scale {scale}: {e}")
    return model, tokenizer, scale


@torch.no_grad()
def encode_steps(labels: list[str], model, tokenizer, device, templates: list[str],
                 prompt_fn=build_step_prompts, max_length: int = 32) -> torch.Tensor:
    """Key-steps to ``(C, 512)`` embeddings: each prompt is encoded and L2-normalised, the
    prompts of a key-step are averaged and the mean is normalised again."""
    out = []
    for label in labels:
        prompts = prompt_fn(label, templates)
        tok = tokenizer(prompts, max_length=max_length, truncation=True,
                        padding="max_length", return_tensors="pt")
        ids, mask = tok.input_ids.to(device), tok.attention_mask.to(device)
        feats = model.encode_text(ids, mask).float()               # (T, 512)
        feats = F.normalize(feats, dim=-1)
        out.append(F.normalize(feats.mean(dim=0), dim=0))
    return torch.stack(out)


def _preprocess(rgb: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """RGB ``(3, H, W)`` float on 0-255 to ``(3, 224, 224)``: resize the shortest side, centre crop,
    normalise."""
    _, H, W = rgb.shape
    if H <= W:
        nh, nw = EGO_CROP, round(W * EGO_CROP / H)
    else:
        nh, nw = round(H * EGO_CROP / W), EGO_CROP
    x = F.interpolate(rgb[None], size=(nh, nw), mode="bilinear",
                      align_corners=False, antialias=True)[0]
    t, left = (nh - EGO_CROP) // 2, (nw - EGO_CROP) // 2
    x = x[:, t:t + EGO_CROP, left:left + EGO_CROP]
    return (x - mean) / std


@torch.inference_mode()
def _encode_windows(windows, model) -> np.ndarray:
    """Windows ``(num_frames, 3, 224, 224)`` to raw features ``(B, 512)``."""
    pv = torch.stack(windows)                                      # (B, T, 3, 224, 224)
    pv = pv.permute(0, 2, 1, 3, 4).contiguous()                    # (B, 3, T, 224, 224)
    pv = pv.to(dtype=next(model.parameters()).dtype)
    return model.encode_image(pv).float().cpu().numpy()


def _windows(frames, model, device, num_frames: int, stride: int,
             batch_size: int) -> np.ndarray | None:
    """Sliding windows of ``num_frames`` consecutive (already subsampled) BGR frames, one every
    ``stride`` frames; the last window is padded by repeating its last frame."""
    import cv2

    mean = torch.tensor(EGO_MEAN, device=device).view(3, 1, 1)
    std = torch.tensor(EGO_STD, device=device).view(3, 1, 1)
    buf: deque = deque(maxlen=num_frames)
    pend: list = []
    out: list[np.ndarray] = []
    s = -1
    last_start = None

    def flush():
        if pend:
            out.append(_encode_windows(pend, model))
            pend.clear()

    for frame in frames:
        s += 1
        rgb_np = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # Downscale on the CPU first: a float 4K frame on the GPU takes ~100 MB.
        h0, w0 = rgb_np.shape[:2]
        if min(h0, w0) > EGO_CROP:
            nh, nw = ((EGO_CROP, round(w0 * EGO_CROP / h0)) if h0 <= w0
                      else (round(h0 * EGO_CROP / w0), EGO_CROP))
            rgb_np = cv2.resize(rgb_np, (nw, nh), interpolation=cv2.INTER_AREA)
        rgb = torch.from_numpy(np.ascontiguousarray(rgb_np)).to(device).float().permute(2, 0, 1)
        buf.append(_preprocess(rgb, mean, std))
        if len(buf) == num_frames and (s - (num_frames - 1)) % stride == 0:
            last_start = s - (num_frames - 1)
            pend.append(torch.stack(list(buf)))
            if len(pend) == batch_size:
                flush()

    if buf and (last_start is None or last_start != s - (num_frames - 1)):
        window = list(buf)
        while len(window) < num_frames:
            window.append(window[-1])
        pend.append(torch.stack(window))
    flush()
    return np.concatenate(out, axis=0) if out else None


def _frames_opencv(video_path: Path, frame_sample: int):
    """Every ``frame_sample``-th frame of a video, read with OpenCV."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return
    raw = -1
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            raw += 1
            if raw % frame_sample == 0:
                yield frame
    finally:
        cap.release()


def extract_video_features(video_path: str | Path, model, device, num_frames: int = 4,
                           stride: int = 1, frame_sample: int = 16, batch_size: int = 16,
                           ffmpeg_bin: str | None = None) -> np.ndarray | None:
    """Features ``(W, 512)`` of one video: one window of ``num_frames`` frames, taken every
    ``frame_sample`` video frames, every ``stride`` frames. Frames are read with OpenCV, or with
    ffmpeg when ``ffmpeg_bin`` is given."""
    frames = (frames_ffmpeg(Path(video_path), frame_sample, ffmpeg_bin) if ffmpeg_bin
              else _frames_opencv(Path(video_path), frame_sample))
    return _windows(frames, model, device, num_frames, stride, batch_size)
