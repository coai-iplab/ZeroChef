"""Data preparation: EgoVideo features of every video and text embeddings of every vocabulary.

Both are computed once and stored under the folders of :func:`zerochef.configure`::

    import zerochef as zc

    zc.configure(root="/data/zerochef")
    zc.features.apply_patch("/opt/EgoVideo")                  # once, on the cloned repository
    for subset, folder in videos.items():                      # videos of each subset
        zc.features.extract_features(subset, folder, ckpt=CKPT, egovideo_root=ROOT)
    zc.features.encode_vocabularies(ckpt=CKPT, egovideo_root=ROOT)

Every video gets one feature every 2/3 s (1.5 fps), computed on that frame and the three that
precede it, so each feature covers the 2 s of video that end at its frame.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..data.egoprocel import SUBSETS, get_subset, load_subset, load_union
from ..data.text_embeddings import save_text_embeddings
from ..prompts.builder import TEMPLATE_SETS, build_step_prompts, phrase_prompts
from ..prompts.rephrasings import REPHRASINGS, TRAINING_PHRASINGS
from .egovideo_patch import PATCH, apply_patch

#: Time between two features (s). Subsets with a fixed frame rate use a fixed ``frame_sample``;
#: PC Assembly, PC Disassembly and EPIC-Tents compute it per video from this step.
FEATURE_STEP = 0.6666667

#: Extraction settings of each subset.
#:
#: * ``frame_sample``: video frames between two features, or ``None`` to derive it per video as
#:   ``round(FEATURE_STEP * fps)``;
#: * ``pattern``: glob of the videos under the video folder (default: every video file in it);
#: * ``strip_suffix``: drop a trailing ``-NNN`` from the video name, so that it matches the
#:   annotation file (``Head_19-005.mp4`` -> ``Head_19.npy``);
#: * ``ffmpeg``: read frames with ffmpeg instead of OpenCV.
EXTRACTION: dict[str, dict] = {
    "egtea": dict(frame_sample=16),
    "cmu": dict(frame_sample=20, pattern="**/*7150991*.avi"),
    "meccano": dict(frame_sample=8),
    "pc_assembly": dict(frame_sample=None, strip_suffix=True),
    "pc_disassembly": dict(frame_sample=None, strip_suffix=True),
    "epic_tent": dict(frame_sample=None, ffmpeg=True),
}

_VIDEO_EXT = {".mp4", ".mkv", ".avi", ".mov"}


def _expected_windows(video: Path, frame_sample: int, num_frames: int, stride: int) -> int:
    import cv2
    cap = cv2.VideoCapture(str(video))
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.release()
    return max(1, int((n / max(1, frame_sample) - num_frames) // stride) + 1) if n else 0


def extract_features(subset: str, videos_dir: str | Path, *, ckpt: str | Path,
                     egovideo_root: str | Path | None = None, output_dir: str | Path | None = None,
                     ffmpeg: str = "ffmpeg", batch_size: int = 16, limit: int | None = None,
                     device=None) -> list[Path]:
    """Extract the EgoVideo features of the videos of one subset.

    Writes ``<output_dir>/<video>.npy`` (``(W, 512)`` float32, raw features) for every video in
    ``videos_dir``, skipping those already done; ``output_dir`` defaults to the features folder of
    :func:`zerochef.configure`. A file is not saved when the decoder stops early (fewer than half
    the expected windows): run again to retry it. ``ffmpeg`` (>= 7) is only used for EPIC-Tents.
    Returns the files written.
    """
    import cv2
    import torch

    from ..experiments import paths
    from .egovideo import extract_video_features, load_egovideo

    s = get_subset(subset)
    opts = EXTRACTION[s.key]
    out_dir = Path(output_dir) if output_dir is not None else paths().features
    out_dir.mkdir(parents=True, exist_ok=True)
    videos_dir = Path(videos_dir)
    src = videos_dir.glob(opts["pattern"]) if opts.get("pattern") else videos_dir.iterdir()
    vids = sorted(p for p in src if p.suffix.lower() in _VIDEO_EXT)
    if limit:
        vids = vids[:limit]
    if not vids:
        raise FileNotFoundError(f"no videos of {s.name} in {videos_dir}")

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _, _ = load_egovideo(ckpt, egovideo_root, num_frames=4, device=device)
    written = []
    for i, vp in enumerate(vids):
        name = vp.stem.rsplit("-", 1)[0] if opts.get("strip_suffix") and "-" in vp.stem else vp.stem
        out = out_dir / f"{name}.npy"
        if out.exists():
            continue
        fs = opts["frame_sample"]
        if fs is None:
            cap = cv2.VideoCapture(str(vp))
            fps = cap.get(cv2.CAP_PROP_FPS)
            cap.release()
            fs = max(1, round(FEATURE_STEP * fps))
        try:
            feats = extract_video_features(vp, model, device, num_frames=4, stride=1,
                                           frame_sample=fs, batch_size=batch_size,
                                           ffmpeg_bin=ffmpeg if opts.get("ffmpeg") else None)
        except Exception as e:                    # one unreadable video does not stop the others
            print(f"[{i + 1}/{len(vids)}] {vp.name}: error, not saved: {e}")
            continue
        if feats is None:
            print(f"[{i + 1}/{len(vids)}] {vp.name}: no frames read")
            continue
        expected = _expected_windows(vp, fs, 4, 1)
        if expected and feats.shape[0] < 0.5 * expected:
            print(f"[{i + 1}/{len(vids)}] {vp.name}: {feats.shape[0]} windows instead of about "
                  f"{expected}, the decoder stopped early; not saved, run again")
            continue
        np.save(out, feats.astype(np.float32))
        written.append(out)
        print(f"[{i + 1}/{len(vids)}] {name}: {feats.shape} (frame_sample {fs})")
    return written


def encode_vocabularies(*, ckpt: str | Path, egovideo_root: str | Path | None = None,
                        text_dir: str | Path | None = None, max_length: int = 32,
                        device=None) -> None:
    """Encode every vocabulary used in the paper with the EgoVideo text tower.

    Writes to ``text_dir`` (default: the text folder of :func:`zerochef.configure`):

    * ``<subset>.npz`` for each subset and ``union.npz`` (127 classes);
    * ``<subset>_rephrased{1,2,3}.npz`` and ``union_rephrased{1,2,3}.npz``: each key-step replaced
      by one of its rephrasings (:data:`~zerochef.prompts.rephrasings.REPHRASINGS`);
    * ``<subset>_paraphrase{1..4}.npz`` and ``union_paraphrase{1..4}.npz``: the phrasings of
      paraphrase augmentation (:data:`~zerochef.prompts.rephrasings.TRAINING_PHRASINGS`).

    Needs the annotations (for the class names). The background row is the same in every file.
    """
    import torch

    from ..experiments import paths
    from .egovideo import encode_steps, load_egovideo

    ann = paths().annotations
    text_dir = Path(text_dir) if text_dir is not None else paths().text
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, scale = load_egovideo(ckpt, egovideo_root, num_frames=4, device=device)
    print(f"EgoVideo text tower | device {device} | logit_scale {scale:.4f}")

    def encode(labels, templates, prompt_fn=build_step_prompts) -> np.ndarray:
        return encode_steps(labels, model, tokenizer, device, templates=templates,
                            prompt_fn=prompt_fn, max_length=max_length).cpu().numpy()

    union = load_union(ann)["classes"]
    sets = {"rephrased": REPHRASINGS, "paraphrase": TRAINING_PHRASINGS}
    lut: dict[str, np.ndarray] = {}
    variant_lut: dict[str, list[dict[str, np.ndarray]]] = {
        name: [{} for _ in range(len(next(iter(ph.values()))))] for name, ph in sets.items()}
    for key in SUBSETS:
        classes = load_subset(key, ann)["classes"]
        tmpl = TEMPLATE_SETS[key]
        emb = encode(classes, tmpl)
        save_text_embeddings(text_dir / f"{key}.npz", classes, emb, scale)
        for c, e in zip(classes, emb):
            lut.setdefault(c, e)          # the background row comes from the first subset
        print(f"{key}: {len(classes) - 1} key-steps + background")
        steps = [c for c in classes if c != "background"]
        for name, phrasings in sets.items():
            missing = [c for c in steps if c not in phrasings]
            if missing:
                raise KeyError(f"{key}: no {name} phrasings for {missing[:3]}")
            for i, variant in enumerate(variant_lut[name]):
                new = emb.copy()
                enc = encode([phrasings[c][i] for c in steps], tmpl, phrase_prompts)
                for c, e in zip(steps, enc):
                    new[classes.index(c)] = e
                    variant.setdefault(c, e)
                save_text_embeddings(text_dir / f"{key}_{name}{i + 1}.npz", classes, new, scale)
                cos = np.sum(enc * emb[[classes.index(c) for c in steps]], axis=1)
                print(f"  {name}{i + 1}: cosine with the original, mean {cos.mean():.3f} "
                      f"(min {cos.min():.3f})")

    emb_union = np.stack([lut[c] for c in union])
    save_text_embeddings(text_dir / "union.npz", union, emb_union, scale)
    for name, variants in variant_lut.items():
        for i, variant in enumerate(variants):
            new = emb_union.copy()
            for j, c in enumerate(union):
                if c != "background":
                    new[j] = variant[c]
            save_text_embeddings(text_dir / f"union_{name}{i + 1}.npz", union, new, scale)
    print(f"union: {len(union) - 1} key-steps + background; files in {text_dir}")


__all__ = ["EXTRACTION", "FEATURE_STEP", "PATCH", "apply_patch", "extract_features",
           "encode_vocabularies"]
