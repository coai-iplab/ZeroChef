"""The experiments of the paper, one function each.

Every function trains and tests what the paper describes, saves the :class:`~zerochef.results.Result`
as JSON under the runs folder, and returns it. A second call with the same arguments loads the
saved result instead of training again (``force=True`` recomputes it). Results therefore
accumulate on disk, and :mod:`zerochef.paper` builds the tables from them.

Example::

    import zerochef as zc

    zc.configure(root="/data/zerochef")          # annotations/, features/, text/, runs/
    r = zc.specialist("egtea", model="miniroad", seed=0)
    print(r.summary())                            # mode filter, mean over the three folds
    g = zc.generalist(model="miniroad", seed=0)
    print(g.summary(by="subset"))                 # restricted vocabulary, one entry per subset
    z = zc.lodo("pc_assembly", model="miniroad", seed=0)

Each function also accepts any field of :class:`~zerochef.training.config.TrainConfig` sections
as a keyword argument (``epochs=10``, ``lr=1e-3``, ``hidden=320``, ...); the run is then saved
under a different name.
"""
from __future__ import annotations

import hashlib
import json
import os
import warnings
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Callable

from .data.egoprocel import SUBSETS, UNION_FRAME_SAMPLE, get_subset
from .evaluation.transfer import cosine_match as _cosine_match
from .evaluation.transfer import zero_shot
from .models import PAPER_CONFIGS
from .results import Result
from .training.config import (InferenceConfig, LossConfig, ModelConfig, TrainConfig,
                              TrainingConfig, WindowConfig)
from .training.trainer import train_all

#: Names of the three rephrased vocabularies (test time, Table 5).
REPHRASINGS = ("rephrased1", "rephrased2", "rephrased3")
#: Names of the four extra phrasings used for paraphrase augmentation (training only).
PARAPHRASES = ("paraphrase1", "paraphrase2", "paraphrase3", "paraphrase4")


@dataclass
class Paths:
    """Where the data and the results live."""

    annotations: Path = Path("data/annotations")   #: EgoProceL annotation root
    features: Path = Path("data/features")         #: ``<video>.npy`` for every video
    text: Path = Path("data/text")                 #: vocabulary files (``egtea.npz``, ``union.npz``, ...)
    runs: Path = Path("runs")                      #: results and checkpoints

    def text_file(self, name: str, variant: str | None = None) -> Path:
        """Vocabulary file of a subset (or of ``"union"``), optionally a rephrased variant."""
        stem = "union" if name == "union" else get_subset(name).key
        return self.text / (f"{stem}.npz" if variant is None else f"{stem}_{variant}.npz")


def _default_paths() -> Paths:
    root = os.environ.get("ZEROCHEF_ROOT")
    p = Paths() if root is None else Paths(*(Path(root) / n for n in
                                            ("annotations", "features", "text", "runs")))
    for f, env in (("annotations", "ZEROCHEF_ANNOTATIONS"), ("features", "ZEROCHEF_FEATURES"),
                   ("text", "ZEROCHEF_TEXT"), ("runs", "ZEROCHEF_RUNS")):
        if os.environ.get(env):
            setattr(p, f, Path(os.environ[env]))
    return p


_PATHS = _default_paths()


def configure(root: str | Path | None = None, *, annotations: str | Path | None = None,
              features: str | Path | None = None, text: str | Path | None = None,
              runs: str | Path | None = None) -> Paths:
    """Set the data and result folders, and return them.

    With ``root``, the four folders are ``root/annotations``, ``root/features``, ``root/text`` and
    ``root/runs``; the other arguments override single folders. The defaults come from the
    environment variables ``ZEROCHEF_ROOT``, ``ZEROCHEF_ANNOTATIONS``, ``ZEROCHEF_FEATURES``,
    ``ZEROCHEF_TEXT`` and ``ZEROCHEF_RUNS``, then from ``data/...`` and ``runs`` in the
    working directory.
    """
    if root is not None:
        root = Path(root)
        _PATHS.annotations, _PATHS.features = root / "annotations", root / "features"
        _PATHS.text, _PATHS.runs = root / "text", root / "runs"
    for name, value in (("annotations", annotations), ("features", features), ("text", text),
                        ("runs", runs)):
        if value is not None:
            setattr(_PATHS, name, Path(value))
    return _PATHS


def paths() -> Paths:
    """The current data and result folders."""
    return _PATHS


# ------------------------------------------------------------------------------------------------
# jobs: a result file and the function that computes it
# ------------------------------------------------------------------------------------------------
@dataclass
class Job:
    """One experiment: where its result is saved and how to compute it."""

    name: str
    path: Path
    compute: Callable[[], dict]
    #: names of vocabularies the saved result must contain to be reused
    needs_texts: tuple[str, ...] = ()

    def done(self) -> bool:
        if not self.path.exists():
            return False
        if self.needs_texts:
            have = set(Result.load(self.path).texts)
            return set(self.needs_texts) <= have
        return True

    def __call__(self, force: bool = False) -> Result:
        if not force and self.done():
            return Result.load(self.path)
        print(f"\n=== {self.name} ===")
        res = Result(self.compute())
        res["name"] = self.name
        res.save(self.path)
        return Result.load(self.path)       # exactly what a later call will load

    def __repr__(self) -> str:
        return f"Job({self.name!r}, done={self.path.exists()})"


_SECTIONS = {"model": ModelConfig, "window": WindowConfig, "training": TrainingConfig,
             "loss": LossConfig, "inference": InferenceConfig}


def _apply(cfg: TrainConfig, overrides: dict) -> TrainConfig:
    """Set fields of the config sections by name (``epochs=10`` sets ``cfg.training.epochs``)."""
    for key, value in overrides.items():
        for section, kind in _SECTIONS.items():
            if key in {f.name for f in fields(kind)}:
                setattr(getattr(cfg, section), key, value)
                break
        else:
            raise TypeError(f"unknown argument {key!r}")
    return cfg


def _tag(model: str, head: str | None, seed: int, fraction: float | None = None,
         augment: bool = False, overrides: dict | None = None) -> str:
    parts = [model] + ([head] if head else [])
    overrides = dict(overrides or {})
    hidden = overrides.pop("hidden", None)
    if hidden is not None and hidden != PAPER_CONFIGS[model]["hidden"]:
        parts.append(f"h{hidden}")
    if fraction is not None:
        parts.append(f"f{fraction:g}")
    if augment:
        parts.append("aug")
    if overrides:
        digest = hashlib.sha1(json.dumps(overrides, sort_keys=True, default=str).encode())
        parts.append("o" + digest.hexdigest()[:8])
    return "-".join(parts + [f"s{seed}"])


def _rephrasings(name: str, rephrasings: bool | None) -> tuple[dict[str, str], tuple[str, ...]]:
    """Rephrased vocabularies to test with, and those a saved result must contain to be reused.

    ``None``: those that exist on disk, and any saved result is reused. ``True``: all three are
    required. ``False``: none.
    """
    if rephrasings is False:
        return {}, ()
    files = {r: _PATHS.text_file(name, r) for r in REPHRASINGS}
    found = {r: str(f) for r, f in files.items() if f.exists()}
    if rephrasings is True:
        missing = [str(f) for f in files.values() if not f.exists()]
        if missing:
            raise FileNotFoundError(f"rephrased vocabularies not found: {missing}; see "
                                    f"zerochef.features.encode_vocabularies")
        return found, tuple(found)
    return found, ()


def _paraphrases(name: str) -> list[str]:
    files = [_PATHS.text_file(name, p) for p in PARAPHRASES]
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        raise FileNotFoundError(f"paraphrase augmentation needs {missing}; see "
                                f"zerochef.features.encode_vocabularies")
    return [str(f) for f in files]


def _config(dataset: str, model: str, head: str, seed: int, overrides: dict) -> TrainConfig:
    if dataset == "union":
        text, frame_sample = _PATHS.text_file("union"), UNION_FRAME_SAMPLE
    else:
        s = get_subset(dataset)
        dataset, text, frame_sample = s.key, _PATHS.text_file(s.key), s.frame_sample
    cfg = TrainConfig(ann_root=str(_PATHS.annotations), features_dir=str(_PATHS.features),
                      text_embeds=str(text), dataset=dataset,
                      model=ModelConfig.paper(model, head),
                      window=WindowConfig(frame_sample=frame_sample))
    cfg.training.seed = seed
    return _apply(cfg, overrides)


# ------------------------------------------------------------------------------------------------
# specialists, generalists, zero-shot transfer, fine-tuning, cosine-match
# ------------------------------------------------------------------------------------------------
def specialist_job(subset: str, model: str = "miniroad", head: str = "text", seed: int = 0, *,
                   fraction: float | None = None, augment: bool = False,
                   rephrasings: bool | None = None, device=None, **overrides) -> Job:
    """The :class:`Job` of :func:`specialist`, without running it."""
    s = get_subset(subset)
    cfg = _config(s.key, model, head, seed, overrides)
    cfg.train_fraction = fraction
    if augment:
        cfg.train_text_variants = _paraphrases(s.key)
    needs: tuple[str, ...] = ()
    if head == "text":
        cfg.text_variants, needs = _rephrasings(s.key, rephrasings)
    tag = _tag(model, head, seed, fraction, augment, overrides)
    return Job(f"specialist {s.key} {tag}", _PATHS.runs / "specialist" / s.key / f"{tag}.json",
               lambda: train_all(cfg, device), needs)


def specialist(subset: str, model: str = "miniroad", head: str = "text", seed: int = 0, *,
               fraction: float | None = None, augment: bool = False,
               rephrasings: bool | None = None, device=None, force: bool = False,
               **overrides) -> Result:
    """Train and test a specialist: a model trained and tested on one subset, over three folds.

    Args:
        subset: ``"egtea"``, ``"cmu"``, ``"meccano"``, ``"pc_assembly"``, ``"pc_disassembly"``
            or ``"epic_tent"`` (paper names such as ``"EGTEA Gaze+"`` work too).
        model: ``"xlstm"``, ``"mamba"``, ``"miniroad"`` or ``"protas"``, in the configuration of
            the paper.
        head: ``"text"`` (open vocabulary) or ``"linear"`` (closed vocabulary).
        seed: random seed (the paper uses 0, 1 and 2).
        fraction: train on this fraction of the training videos of every fold (Fig. 4).
        augment: paraphrase augmentation (Table 5).
        rephrasings: with the text head, also test on the three rephrased vocabularies.
            ``None``: if their files exist; ``True``: required; ``False``: never.
        device: where to train, e.g. ``"cuda:1"`` (default: the GPU if there is one).
        force: train again even if a saved result exists.
        **overrides: fields of the configuration sections, e.g. ``epochs=10``.
    """
    return specialist_job(subset, model, head, seed, fraction=fraction, augment=augment,
                          rephrasings=rephrasings, device=device, **overrides)(force)


def generalist_job(model: str = "miniroad", head: str = "text", seed: int = 0, *,
                   fraction: float | None = None, fraction_subset: str | None = None,
                   augment: bool = False, rephrasings: bool | None = None, device=None,
                   **overrides) -> Job:
    """The :class:`Job` of :func:`generalist`, without running it."""
    cfg = _config("union", model, head, seed, overrides)
    cfg.eval_restricted = True
    if fraction is not None:
        if fraction_subset is None:
            raise ValueError("fraction needs fraction_subset: the subset whose videos are reduced")
        cfg.train_fraction = fraction
        cfg.fraction_subset = get_subset(fraction_subset).union_key
    if augment:
        cfg.train_text_variants = _paraphrases("union")
    needs: tuple[str, ...] = ()
    if head == "text":
        cfg.text_variants, needs = _rephrasings("union", rephrasings)
    tag = _tag(model, head, seed, fraction, augment, overrides)
    folder = _PATHS.runs / "generalist"
    if fraction is not None:
        folder = folder / get_subset(fraction_subset).key
    return Job(f"generalist {tag}" + (f" {fraction_subset}" if fraction is not None else ""),
               folder / f"{tag}.json", lambda: train_all(cfg, device), needs)


def generalist(model: str = "miniroad", head: str = "text", seed: int = 0, *,
               fraction: float | None = None, fraction_subset: str | None = None,
               augment: bool = False, rephrasings: bool | None = None, device=None,
               force: bool = False, **overrides) -> Result:
    """Train and test a generalist: one model trained on the union of the six subsets.

    Every test video is evaluated both on the 127 classes of the union (``vocab="full"``) and on
    the key-steps of its own subset plus the background (``vocab="restricted"``), which the paper
    reports. With ``fraction`` and ``fraction_subset``, only that fraction of the training videos
    of ``fraction_subset`` is kept (the joint model of Fig. 4). ``hidden=...`` changes the width
    (Table 3). Other arguments as in :func:`specialist`.
    """
    return generalist_job(model, head, seed, fraction=fraction, fraction_subset=fraction_subset,
                          augment=augment, rephrasings=rephrasings, device=device,
                          **overrides)(force)


def lodo_checkpoint(subset: str, model: str = "miniroad", seed: int = 0, **overrides) -> Path:
    """Path of the LODO model trained without ``subset``."""
    s = get_subset(subset)
    return _PATHS.runs / "lodo" / s.key / f"{_tag(model, None, seed, overrides=overrides)}.pt"


def lodo_job(subset: str, model: str = "miniroad", seed: int = 0, *,
             rephrasings: bool | None = None, device=None, **overrides) -> Job:
    """The :class:`Job` of :func:`lodo`, without running it."""
    s = get_subset(subset)
    ckpt = lodo_checkpoint(s.key, model, seed, **overrides)
    tag = _tag(model, None, seed, overrides=overrides)
    found, needs = _rephrasings(s.key, rephrasings)
    texts = {"original": str(_PATHS.text_file(s.key)), **found}

    def compute() -> dict:
        train_path = ckpt.with_name(f"{tag}-train.json")
        if not ckpt.exists():
            cfg = _config("union", model, "text", seed, overrides)
            cfg.holdout = s.union_key
            cfg.save_checkpoint = str(ckpt)
            train = Result(train_all(cfg, device))
            train["name"] = f"lodo training without {s.key} {tag}"
            train.save(train_path)
        res = zero_shot(ckpt, s.key, _PATHS.annotations, _PATHS.features, texts, device=device)
        res["training"] = str(train_path)
        return res

    return Job(f"lodo {s.key} {tag}", _PATHS.runs / "lodo" / s.key / f"{tag}.json", compute,
               needs)


def lodo(subset: str, model: str = "miniroad", seed: int = 0, *,
         rephrasings: bool | None = None, device=None, force: bool = False,
         **overrides) -> Result:
    """Zero-shot transfer, leave-one-dataset-out.

    Trains the text-head model on the union of the other five subsets over three folds, keeps the
    model of the fold with the best test edit on those five subsets, and tests it on every video
    of ``subset``, whose key-steps it has never seen. The model is saved (see
    :func:`lodo_checkpoint`) and reused by :func:`finetune`. ``force=True`` re-runs the test only;
    delete the checkpoint to train again.
    """
    return lodo_job(subset, model, seed, rephrasings=rephrasings, device=device,
                    **overrides)(force)


def finetune_job(subset: str, fraction: float, model: str = "miniroad", seed: int = 0, *,
                 device=None, **overrides) -> Job:
    """The :class:`Job` of :func:`finetune`, without running it."""
    s = get_subset(subset)
    ckpt = lodo_checkpoint(s.key, model, seed, **overrides)
    cfg = _config(s.key, model, "text", seed, overrides)
    cfg.train_fraction = fraction
    cfg.init_from = str(ckpt)
    tag = _tag(model, None, seed, fraction, overrides=overrides)

    def compute() -> dict:
        if not ckpt.exists():
            lodo(s.key, model, seed, device=device, **overrides)
        return train_all(cfg, device)

    return Job(f"finetune {s.key} {tag}", _PATHS.runs / "finetune" / s.key / f"{tag}.json", compute)


def finetune(subset: str, fraction: float, model: str = "miniroad", seed: int = 0, *,
             device=None, force: bool = False, **overrides) -> Result:
    """Fine-tune the LODO model on a fraction of the training videos of ``subset``.

    Same folds and protocol as :func:`specialist` with ``fraction``, but every fold starts from
    the model trained without ``subset`` (trained first if missing). ``fraction=0.1`` is the
    *LODO + 10%* column of Table 4.
    """
    return finetune_job(subset, fraction, model, seed, device=device, **overrides)(force)


def cosine_match_job(subset: str, filters=("none", "mode_causal")) -> Job:
    """The :class:`Job` of :func:`cosine_match`, without running it."""
    s = get_subset(subset)
    return Job(f"cosine-match {s.key}", _PATHS.runs / "cosine_match" / f"{s.key}.json",
               lambda: _cosine_match(s.key, _PATHS.annotations, _PATHS.features,
                                     _PATHS.text_file(s.key), filters))


def cosine_match(subset: str, *, force: bool = False) -> Result:
    """Training-free baseline on every video of ``subset``: each frame takes the class whose text
    embedding is closest to its EgoVideo feature."""
    return cosine_match_job(subset)(force)


def subsets() -> list[str]:
    """Keys of the six subsets, in the order of the paper's tables."""
    return list(SUBSETS)


def check_data(verbose: bool = True) -> dict[str, dict]:
    """Count, for each subset, the annotated videos, those with features and the vocabulary files.

    Returns ``{subset: {"annotated", "with_features", "expected", "text"}}``.
    """
    from .data.egoprocel import load_subset
    out = {}
    for key, s in SUBSETS.items():
        row = {"expected": s.n_videos, "annotated": 0, "with_features": 0,
               "text": _PATHS.text_file(key).exists()}
        folder = _PATHS.annotations / s.folder
        if folder.exists():
            d = load_subset(key, _PATHS.annotations)
            row["annotated"] = len(d["videos"])
            row["with_features"] = sum((_PATHS.features / f"{v}.npy").exists() for v in d["videos"])
        out[key] = row
        if verbose:
            print(f"{s.name:15s} annotated {row['annotated']:4d}  with features "
                  f"{row['with_features']:4d}  (paper: {s.n_videos})  vocabulary "
                  f"{'ok' if row['text'] else 'missing'}")
    if verbose:
        print(f"{'union':15s} vocabulary {'ok' if _PATHS.text_file('union').exists() else 'missing'}")
        if out and not any(r["annotated"] for r in out.values()):
            warnings.warn(f"no annotations found under {_PATHS.annotations}")
    return out
