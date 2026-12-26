"""EgoProceL key-step annotations: parsing, vocabularies, folds and per-window labels.

ZeroChef uses the key-step annotations released with EgoProceL (Bansal et al., ECCV 2022) for six
egocentric subsets. Every annotation file is a CSV with one row per key-step segment::

    start_sec,end_sec,"N. description"

Gaps between segments are background, and a key-step may occur several times in a video.

Expected layout under the annotation root (one folder per subset)::

    <annotations>/
        EGTEA_GAZE++/annotation/<Recipe>/<video>.csv
        CMU_Kitchens/<Recipe>/<Subject>_Video/<camera>.csv   # only the egocentric camera 7150991
        MECCANO/<video>.csv
        pc_assembly/<video>.csv
        pc_disassembly/<video>.csv
        epic_tent/<video>.csv

The stem of a CSV identifies the video, and must match the stem of its feature file
(``<features>/<stem>.npy``).

Canonical key-step names. Descriptions contain typos and variants, and a few rows carry a wrong
step number. For each (recipe, step number) the majority description is taken as canonical, and
every row is assigned to the canonical description with the largest token overlap (Jaccard
>= 0.6), falling back to its step number otherwise.
"""
from __future__ import annotations

import fnmatch
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

#: EGTEA Gaze+ frame rate, also the nominal frame rate of the union of the six subsets.
FPS = 24
# EGTEA writes "2. Cut ...", CMU-MMAC writes "1 break egg": the dot after the number is optional.
_STEP_RE = re.compile(r"^\s*(\d+)\s*[.\s]\s*(.+)$")

#: CMU-MMAC has five synchronised cameras with identical annotations; 7150991 is the egocentric one.
CMU_VIEW = "7150991"
CMU_FPS = 30
#: CMU-MMAC annotation files left out of the paper's 162 videos (166 egocentric files in all):
#: ``S35_7150991-158`` repeats ``S35_Eggs_7150991-158`` under a malformed name and has no feature
#: file. The other three, in folders spelled ``*_video``, are not matched by the case-sensitive
#: pattern ``*_Video`` (see :func:`_glob`).
CMU_EXCLUDE = frozenset({"S35_7150991-158"})
#: MECCANO: one egocentric view, flat layout (a single task), 12 fps.
MECCANO_FPS = 12.0
#: PC Assembly / Disassembly: flat layout, mixed frame rates (23.976, 59.94 and 11.988 fps).
#: Features are extracted every 2/3 s whatever the frame rate (see
#: :func:`zerochef.features.extract_features`), and the nominal pair (frame_sample=16,
#: fps=24000/1001) reproduces that step exactly.
PC_FPS = 24000 / 1001
#: EPIC-Tents: flat layout, 59.94 fps (60000/1001). The official vocabulary has 12 key-steps, but
#: step 5 never occurs in the released annotations, so 11 key-steps are used.
TENT_FPS = 59.94005994005994


def _norm(desc: str) -> str:
    return re.sub(r"\s+", " ", desc.strip().lower()).strip(" .,")


def _tokens(desc: str) -> set[str]:
    return set(_norm(desc).split())


def _jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def _parse_csv(path: Path) -> list[tuple[float, float, int, str]]:
    """Rows of one annotation file as ``[(start_sec, end_sec, step_number, description)]``."""
    rows = []
    for line in path.read_text(errors="replace").splitlines():
        if not line.strip():
            continue
        parts = line.split(",")
        if len(parts) < 3:
            continue
        try:
            a, b = float(parts[0]), float(parts[1])
        except ValueError:
            continue
        lab = ",".join(parts[2:]).strip().strip(",").strip()
        m = _STEP_RE.match(lab)
        if not m:
            continue
        # Segments of zero or negative length (20 in EPIC-Tents, none elsewhere) cannot be
        # labelled on any grid and are dropped.
        if b <= a:
            continue
        rows.append((a, b, int(m.group(1)), re.sub(r"\s+", " ", m.group(2)).strip()))
    return rows


def _glob(root: Path, pattern: str) -> list[Path]:
    """``root.glob(pattern)``, sorted and case-sensitive on every platform.

    ``Path.glob`` ignores case on Windows and macOS, where ``*_Video`` would also match the three
    CMU-MMAC folders spelled ``*_video`` and give 166 videos instead of 162.
    """
    return sorted(f for f in root.glob(pattern)
                  if fnmatch.fnmatchcase(f.relative_to(root).as_posix(), pattern))


def load_recipe(ann_root: str | Path, recipe: str, glob_pat: str = "*.csv") -> dict:
    """One recipe folder as ``{classes: [background, step1, ...], videos: {video: [(start, end, cls)]}}``.

    ``glob_pat`` selects the CSV files inside the recipe folder: ``*.csv`` for flat folders,
    ``*_Video/*7150991*.csv`` for CMU-MMAC (nested, egocentric camera only).
    """
    rdir = Path(ann_root) / recipe
    per_video = {f.stem: _parse_csv(f) for f in _glob(rdir, glob_pat)}

    # 1) canonical description of each step number (majority vote)
    by_num: dict[int, Counter] = defaultdict(Counter)
    for rows in per_video.values():
        for _, _, n, d in rows:
            by_num[n][_norm(d)] += 1
    canon_by_num = {n: c.most_common(1)[0][0] for n, c in by_num.items()}

    # 2) classes sorted by step number; 0 = background
    nums = sorted(canon_by_num)
    classes = ["background"] + [canon_by_num[n] for n in nums]
    cls_of_desc = {canon_by_num[n]: i + 1 for i, n in enumerate(nums)}
    cls_of_num = {n: i + 1 for i, n in enumerate(nums)}
    canon_tok = {d: _tokens(d) for d in cls_of_desc}

    # 3) assign every row: fuzzy match on the description, otherwise its step number
    videos: dict[str, list[tuple[float, float, int]]] = {}
    for vid, rows in per_video.items():
        segs = []
        for a, b, n, d in rows:
            tok = _tokens(d)
            best, score = max(((c, _jaccard(tok, t)) for c, t in canon_tok.items()),
                              key=lambda x: x[1], default=(None, 0.0))
            cls = cls_of_desc[best] if score >= 0.6 else cls_of_num.get(n, 0)
            segs.append((a, b, cls))
        videos[vid] = sorted(segs)
    return {"classes": classes, "videos": videos}


def load_dataset(ann_root: str | Path, recipes: list[str] | None = None,
                 glob_pat: str = "*.csv", fps: float = FPS) -> dict:
    """A subset organised by recipe (EGTEA Gaze+, CMU-MMAC), with the union of its recipes' key-steps.

    Identical key-steps of different recipes (e.g. "chop vegetables") become a single class.

    Returns ``{classes: [background, ...], videos: {video: [(start, end, cls)]},
    recipe: {video: recipe}, fps}``.
    """
    root = Path(ann_root)
    recipes = recipes or sorted(p.name for p in root.iterdir() if p.is_dir())

    per = {rec: load_recipe(root, rec, glob_pat) for rec in recipes}
    union = sorted({c for d in per.values() for c in d["classes"][1:]})
    classes = ["background"] + union
    idx = {c: i + 1 for i, c in enumerate(union)}

    videos: dict[str, list[tuple[float, float, int]]] = {}
    recipe_of: dict[str, str] = {}
    for rec, d in per.items():
        local = d["classes"]
        for v, segs in d["videos"].items():
            videos[v] = [(a, b, 0 if c == 0 else idx[local[c]]) for a, b, c in segs]
            recipe_of[v] = rec
    return {"classes": classes, "videos": videos, "recipe": recipe_of, "fps": fps}


def load_egtea(ann_root: str | Path) -> dict:
    """EGTEA Gaze+: one folder per recipe, 24 fps."""
    return load_dataset(ann_root)


def load_cmu(ann_root: str | Path, recipes: list[str] | None = None) -> dict:
    """CMU-MMAC: ``<Recipe>/<Subject>_Video/<camera>.csv``, egocentric camera only, 30 fps.

    The files in :data:`CMU_EXCLUDE` are dropped after the vocabulary is built, so the canonical
    key-step names are the same as in the paper.
    """
    d = load_dataset(ann_root, recipes, glob_pat=f"*_Video/*{CMU_VIEW}*.csv", fps=CMU_FPS)
    d["videos"] = {v: s for v, s in d["videos"].items() if v not in CMU_EXCLUDE}
    d["recipe"] = {v: r for v, r in d["recipe"].items() if v not in CMU_EXCLUDE}
    return d


def _load_flat(ann_root: str | Path, recipe_name: str, fps: float) -> dict:
    """A single-task subset whose CSV files sit directly in ``ann_root``."""
    d = load_recipe(ann_root, "", "*.csv")
    return {"classes": d["classes"], "videos": d["videos"],
            "recipe": {v: recipe_name for v in d["videos"]}, "fps": fps}


def load_meccano(ann_root: str | Path) -> dict:
    """MECCANO: 17 key-steps, 12 fps."""
    return _load_flat(ann_root, "MECCANO", MECCANO_FPS)


def load_pc_assembly(ann_root: str | Path) -> dict:
    """PC Assembly: 9 key-steps."""
    return _load_flat(ann_root, "pc_assembly", PC_FPS)


def load_pc_disassembly(ann_root: str | Path) -> dict:
    """PC Disassembly: 9 key-steps."""
    return _load_flat(ann_root, "pc_disassembly", PC_FPS)


def load_epic_tent(ann_root: str | Path) -> dict:
    """EPIC-Tents: 11 key-steps. Stems contain dots (``01.tent.090617.gopro``), so the full stem of
    the CSV must match the full stem of the feature file."""
    return _load_flat(ann_root, "epic_tent", TENT_FPS)


@dataclass(frozen=True)
class Subset:
    """One of the six subsets of ZeroChef."""

    key: str                 #: short name used by the API, e.g. ``"egtea"``
    union_key: str           #: name inside the union and for the held-out subset, e.g. ``"EGTEA"``
    name: str                #: name used in the paper, e.g. ``"EGTEA Gaze+"``
    folder: str              #: annotation folder under the annotation root
    loader: Callable         #: ``loader(folder_path) -> dataset dict``
    fps: float               #: nominal frame rate of the videos
    frame_sample: int        #: video frames between two features (one feature every 2/3 s)
    n_videos: int            #: videos used in the paper (Table 1)
    glob: str = "*.csv"      #: CSV files inside a recipe folder
    rescale: float = 1.0     #: factor on annotation times when the subset enters the union
    flat: bool = True        #: a single task (no recipe folders)


#: The six subsets, in the order of the paper's tables.
SUBSETS: dict[str, Subset] = {
    "egtea": Subset("egtea", "EGTEA", "EGTEA Gaze+", "EGTEA_GAZE++/annotation", load_egtea,
                    FPS, 16, 86, flat=False),
    "cmu": Subset("cmu", "CMU", "CMU-MMAC", "CMU_Kitchens", load_cmu,
                  CMU_FPS, 20, 162, glob=f"*_Video/*{CMU_VIEW}*.csv", flat=False),
    "meccano": Subset("meccano", "MECCANO", "MECCANO", "MECCANO", load_meccano,
                      MECCANO_FPS, 8, 17),
    # PC annotations are rescaled by 1000/1001 in the union, whose nominal grid is 16/24 s.
    "pc_assembly": Subset("pc_assembly", "pc_assembly", "PC Assembly", "pc_assembly",
                          load_pc_assembly, PC_FPS, 16, 14, rescale=1000 / 1001),
    "pc_disassembly": Subset("pc_disassembly", "pc_disassembly", "PC Disassembly",
                             "pc_disassembly", load_pc_disassembly, PC_FPS, 16, 15,
                             rescale=1000 / 1001),
    "epic_tent": Subset("epic_tent", "epic_tent", "EPIC-Tents", "epic_tent", load_epic_tent,
                        TENT_FPS, 40, 29),
}

#: Window geometry of the union of the six subsets: one feature every 16/24 = 2/3 s.
UNION_FRAME_SAMPLE = 16


def get_subset(name: str) -> Subset:
    """The subset called ``name``: its key (``"egtea"``), union key (``"EGTEA"``) or paper name
    (``"EGTEA Gaze+"``), case-insensitive."""
    low = name.lower()
    for s in SUBSETS.values():
        if low in (s.key.lower(), s.union_key.lower(), s.name.lower()):
            return s
    raise KeyError(f"unknown subset {name!r}; expected one of {list(SUBSETS)}")


def load_subset(name: str, ann_root: str | Path) -> dict:
    """Annotations of one subset, read from ``ann_root / subset.folder``."""
    s = get_subset(name)
    return s.loader(Path(ann_root) / s.folder)


def subset_of_recipe(recipe: str) -> str:
    """Union key of the subset from the ``recipe`` field written by :func:`load_union`
    (``"EGTEA/<recipe>"``, ``"CMU/<recipe>"``, or the subset name for single-task subsets)."""
    return recipe.split("/", 1)[0]


def subset_vocab_columns(classes: list[str], root: str | Path,
                         exclude: str | None = None) -> dict[str, list[int]]:
    """Union key -> columns of ``classes`` that belong to that subset, background included.

    Used by the restricted-vocabulary evaluation of the generalist: at test time a video is
    classified among the key-steps of its own subset plus the background, which is exactly the
    vocabulary of the corresponding specialist.
    """
    root = Path(root)
    excluded = get_subset(exclude).union_key if exclude is not None else None
    idx = {c: i for i, c in enumerate(classes)}
    cols: dict[str, list[int]] = {}
    for s in SUBSETS.values():
        if s.union_key == excluded:
            continue
        own = s.loader(root / s.folder)["classes"][1:]
        missing = [c for c in own if c not in idx]
        if missing:
            raise KeyError(f"subset {s.union_key}: {len(missing)} key-steps are missing from the "
                           f"vocabulary (e.g. {missing[:3]})")
        cols[s.union_key] = [0] + sorted(idx[c] for c in own)
    return cols


def load_union(root: str | Path, exclude: str | None = None) -> dict:
    """Union of the six subsets (126 key-steps plus background), for the generalist and for LODO.

    All features share one temporal grid (one feature every 2/3 s, each covering 2 s), and every
    window is labelled on the nominal pair (frame_sample=16, fps=24). This is exact for EGTEA
    (16/24), CMU-MMAC (20/30) and MECCANO (8/12). PC videos have a real step of 2/3 * 1001/1000 s,
    so their annotation times are rescaled by 1000/1001; EPIC-Tents times are used as they are.

    ``recipe`` is ``"EGTEA/<recipe>"``, ``"CMU/<recipe>"`` or the subset name, so folds are
    stratified by domain and results can be broken down by subset.

    ``exclude``: a subset left out (leave-one-dataset-out). The vocabulary then contains only the
    key-steps of the five remaining subsets, and those of the excluded subset are never seen.
    """
    root = Path(root)
    excluded = get_subset(exclude).union_key if exclude is not None else None
    parts = [(s.union_key, s.loader(root / s.folder), s.rescale)
             for s in SUBSETS.values() if s.union_key != excluded]
    union = sorted({c for _, d, _ in parts for c in d["classes"][1:]})
    classes = ["background"] + union
    idx = {c: i + 1 for i, c in enumerate(union)}

    videos: dict[str, list[tuple[float, float, int]]] = {}
    recipe: dict[str, str] = {}
    for name, d, tscale in parts:
        for v, segs in d["videos"].items():
            assert v not in videos, f"video stem shared by two subsets: {v}"
            videos[v] = [(a * tscale, b * tscale, 0 if c == 0 else idx[d["classes"][c]])
                         for a, b, c in segs]
            recipe[v] = f"{name}/{d['recipe'][v]}" if name in ("EGTEA", "CMU") else name
    return {"classes": classes, "videos": videos, "recipe": recipe, "fps": FPS}


def window_time(w: int, num_frames: int, stride: int, frame_sample: int, fps: float = FPS,
                label_at: str = "end") -> float:
    """Time (s) at which window ``w`` is labelled.

    ``end``: the last frame of the window, so the window contains only video that precedes the
    labelled instant (strictly causal, used in the paper). ``center``: the middle frame.
    """
    if label_at == "center":
        sub = w * stride + (num_frames - 1) / 2.0
    elif label_at == "end":
        sub = w * stride + (num_frames - 1)
    else:
        raise ValueError(f"unknown label_at: {label_at!r} (center | end)")
    return sub * frame_sample / fps


def window_labels(segments, W: int, num_frames: int, stride: int, frame_sample: int,
                  fps: float = FPS, label_at: str = "end") -> np.ndarray:
    """Labels of ``W`` consecutive windows, shape ``(W,)``; 0 is background.

    When segments overlap, the shortest one wins.
    """
    y = np.zeros(W, dtype=np.int64)
    for w in range(W):
        t = window_time(w, num_frames, stride, frame_sample, fps, label_at)
        best, best_len = 0, float("inf")
        for a, b, c in segments:
            if a <= t <= b and (b - a) < best_len:
                best, best_len = c, b - a
        y[w] = best
    return y


def video_folds(videos: list[str], k: int = 3, seed: int = 42) -> list[list[str]]:
    """Split videos into ``k`` disjoint folds (the unit is the video, so nothing leaks)."""
    vs = sorted(videos)
    rng = np.random.default_rng(seed)
    rng.shuffle(vs)
    return [vs[i::k] for i in range(k)]


def stratified_video_folds(recipe_of: dict[str, str], k: int = 3, seed: int = 42) -> list[list[str]]:
    """``k`` folds of videos, stratified by recipe (every fold contains videos of every recipe).

    The folds are fixed across models and seeds.
    """
    by_rec: dict[str, list[str]] = {}
    for v, r in recipe_of.items():
        by_rec.setdefault(r, []).append(v)
    folds: list[list[str]] = [[] for _ in range(k)]
    for r in sorted(by_rec):
        for i, part in enumerate(video_folds(by_rec[r], k=k, seed=seed)):
            folds[i] += part
    return folds
