"""Results of experiments and their aggregation.

Every experiment returns a :class:`Result`, which keeps the metrics of each test video in
``records``. A record is a dictionary with these keys, plus one entry per metric
(:data:`zerochef.evaluation.metrics.METRIC_KEYS` and ``seg_ratio``):

==========  ======================================================================================
Key         Value
==========  ======================================================================================
``fold``    1, 2 or 3 for models trained on folds; ``None`` when every video of a subset is
            tested (zero-shot transfer, cosine-match)
``video``   name of the video
``recipe``  its recipe (task)
``subset``  its subset (``"EGTEA"``, ``"CMU"``, ``"MECCANO"``, ``"pc_assembly"``,
            ``"pc_disassembly"``, ``"epic_tent"``)
``text``    vocabulary: ``"original"`` or the name of a rephrased vocabulary
``vocab``   ``"full"``, or ``"restricted"`` for the generalist tested on the key-steps of the
            video's own subset
``filter``  post-processing filter (``"none"``, ``"mode_causal"``)
==========  ======================================================================================

Aggregation follows the paper: metrics are averaged over the test videos of each fold, then over
folds; without folds, over all videos.
"""
from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

from .evaluation.metrics import METRIC_KEYS

ALL_METRICS = [*METRIC_KEYS, "seg_ratio"]


def aggregate(records: list[dict], metrics=ALL_METRICS) -> dict[str, float]:
    """Mean over the videos of each fold, then over folds (over videos when there are no folds)."""
    if not records:
        return {}
    by_fold: dict = defaultdict(list)
    for r in records:
        by_fold[r["fold"]].append(r)
    fold_means = [{m: float(np.mean([r[m] for r in rs])) for m in metrics if m in rs[0]}
                  for _, rs in sorted(by_fold.items(), key=lambda kv: (kv[0] is None, kv[0] or 0))]
    return {m: float(np.mean([f[m] for f in fold_means])) for m in fold_means[0]}


class Result(dict):
    """The output of an experiment: a dictionary with ``records`` and metadata.

    >>> r = zc.specialist("egtea", model="miniroad", seed=0)
    >>> r.summary()["edit"]                      # mode filter, original key-steps
    >>> r.summary(filter="none")
    >>> r.summary(text="rephrased1")
    """

    @property
    def records(self) -> list[dict]:
        return self["records"]

    def select(self, filter: str = "mode_causal", text: str = "original",
               vocab: str | None = None, subset: str | None = None) -> list[dict]:
        """Records of one filter, vocabulary and support. ``vocab=None`` picks ``restricted``
        when the result has it (generalist), ``full`` otherwise."""
        if vocab is None:
            vocab = "restricted" if any(r["vocab"] == "restricted" for r in self.records) else "full"
        out = [r for r in self.records
               if r["filter"] == filter and r["text"] == text and r["vocab"] == vocab]
        if subset is not None:
            from .data.egoprocel import get_subset
            key = get_subset(subset).union_key
            out = [r for r in out if r["subset"] == key]
        return out

    def summary(self, filter: str = "mode_causal", text: str = "original",
                vocab: str | None = None, by: str | None = None) -> dict:
        """Mean metrics (see :func:`aggregate`). With ``by="subset"`` (or ``"recipe"``), one entry
        per group."""
        recs = self.select(filter, text, vocab)
        if by is None:
            return aggregate(recs)
        groups: dict = defaultdict(list)
        for r in recs:
            groups[r[by]].append(r)
        return {g: aggregate(rs) for g, rs in sorted(groups.items())}

    @property
    def texts(self) -> list[str]:
        """Names of the vocabularies the model was tested with."""
        return sorted({r["text"] for r in self.records}, key=lambda t: (t != "original", t))

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(self, indent=1))
        tmp.replace(path)

    @classmethod
    def load(cls, path: str | Path) -> "Result":
        return cls(json.loads(Path(path).read_text()))

    def __repr__(self) -> str:
        s = self.summary()
        head = ", ".join(f"{k}={v:.1f}" for k, v in s.items() if k in METRIC_KEYS)
        return f"Result({self.get('name', '?')}: {head})"
