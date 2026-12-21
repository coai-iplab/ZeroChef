"""A small synthetic copy of the data layout: EgoProceL-style annotations of the six subsets,
random features with a weak class signal, and random vocabulary files (with the rephrased and
paraphrased variants). Lets the whole pipeline run on a CPU in seconds."""
import hashlib

import numpy as np
import pytest

import zerochef as zc
from zerochef.data.egoprocel import SUBSETS, load_subset, load_union
from zerochef.data.text_embeddings import save_text_embeddings

# subset -> (recipes and their steps, layout)
STEPS = {
    "egtea": ({"BaconAndEggs": ["Break eggs", "Beat the eggs", "Fry the bacon"],
               "Salad": ["Wash the lettuce", "Chop vegetables", "Add dressing and mix"]}, "recipes"),
    "cmu": ({"Brownie": ["break eggs", "stir the mixture", "pour the mixture in the pan"],
             "Eggs": ["break eggs", "beat eggs", "fry eggs"]}, "cmu"),
    "meccano": ({"": ["Take the red bar", "Align and screw the red bar", "Put the wheel"]}, "flat"),
    "pc_assembly": ({"": ["Place the RAM and fix it", "Insert the CPU", "Close the case"]}, "flat"),
    "pc_disassembly": ({"": ["Remove the RAM", "Remove the CPU", "Open the case"]}, "flat"),
    "epic_tent": ({"": ["spread tent", "insert stake", "tie top"]}, "flat"),
}
VIDEOS_PER_RECIPE = {"egtea": 4, "cmu": 4, "meccano": 7, "pc_assembly": 6, "pc_disassembly": 6,
                     "epic_tent": 6}


def _unit(name: str, salt: str = "") -> np.ndarray:
    seed = int(hashlib.md5((salt + name).encode()).hexdigest()[:8], 16)
    v = np.random.default_rng(seed).standard_normal(512)
    return (v / np.linalg.norm(v)).astype(np.float32)


def make_synthetic(root):
    rng = np.random.default_rng(0)
    ann, feats, text = root / "annotations", root / "features", root / "text"
    feats.mkdir(parents=True)
    n = 0
    for key, (recipes, layout) in STEPS.items():
        s = SUBSETS[key]
        step = s.frame_sample / s.fps
        for rec, steps in recipes.items():
            for i in range(VIDEOS_PER_RECIPE[key]):
                n += 1
                W = int(rng.integers(50, 90))
                rows, t = [], rng.uniform(1, 4)
                for c in range(len(steps)):
                    length = rng.uniform(4, 12)
                    if t + length > W * step - 1:
                        break
                    rows.append((round(t, 3), round(t + length, 3), c + 1, steps[c]))
                    t += length + rng.uniform(1, 5)
                if layout == "recipes":
                    name, path = f"P{n:02d}-{rec}", ann / s.folder / rec / f"P{n:02d}-{rec}.csv"
                elif layout == "cmu":
                    name = f"S{n:02d}_{rec}_7150991-{n:04d}"
                    path = ann / s.folder / rec / f"S{n:02d}_{rec}_Video" / f"{name}.csv"
                elif key == "epic_tent":
                    name = f"{i + 1:02d}.tent.0906{i:02d}.gopro"
                    path = ann / s.folder / f"{name}.csv"
                else:
                    name, path = f"Head_{n}", ann / s.folder / f"Head_{n}.csv"
                path.parent.mkdir(parents=True, exist_ok=True)
                sep = "" if layout == "cmu" else "."
                path.write_text("".join(f"{a},{b},{c}{sep} {d}\n" for a, b, c, d in rows))
                y = np.zeros(W, dtype=int)
                for w in range(W):
                    for a, b, c, _ in rows:
                        if a <= (w + 3) * step <= b:
                            y[w] = c
                names = ["background"] + steps          # features close to the class embeddings
                x = np.stack([0.8 * _unit(names[c]) for c in y])
                x += 0.05 * rng.standard_normal(x.shape).astype(np.float32)
                if not (key == "meccano" and i == VIDEOS_PER_RECIPE[key] - 1):
                    np.save(feats / f"{name}.npy", x.astype(np.float32))   # one video without features
    vocabs = {k: load_subset(k, ann)["classes"] for k in SUBSETS}
    vocabs["union"] = load_union(ann)["classes"]
    for key, classes in vocabs.items():
        base = np.stack([_unit(c) for c in classes])
        save_text_embeddings(text / f"{key}.npz", classes, base, 14.2857)
        for variant in ("rephrased1", "rephrased2", "rephrased3", "paraphrase1", "paraphrase2",
                        "paraphrase3", "paraphrase4"):
            emb = np.stack([e if c == "background" else
                            (e + 0.5 * _unit(c, variant)) / np.linalg.norm(e + 0.5 * _unit(c, variant))
                            for c, e in zip(classes, base)]).astype(np.float32)
            save_text_embeddings(text / f"{key}_{variant}.npz", classes, emb, 14.2857)
    return root


@pytest.fixture(scope="session")
def synthetic(tmp_path_factory):
    """Root of the synthetic data; :func:`zerochef.configure` points to it."""
    root = make_synthetic(tmp_path_factory.mktemp("zerochef"))
    old = zc.paths()
    saved = (old.annotations, old.features, old.text, old.runs)
    zc.configure(root)
    yield root
    zc.configure(annotations=saved[0], features=saved[1], text=saved[2], runs=saved[3])


#: overrides that make training fast on the synthetic data
FAST = dict(epochs=2, num_workers=0, device="cpu")
