"""The tables and the figure of the paper.

Each function collects the experiments it needs (:mod:`zerochef.experiments`), runs those that
have no saved result yet, and aggregates them as in the paper: metrics are averaged over the test
videos of each fold, then over folds (over all videos for zero-shot transfer and cosine-match),
then over the six subsets with equal weight, and finally over the seeds; ± is the sample standard
deviation across seeds of the six-subset average. Unless stated otherwise the causal mode filter
is used, and the generalist is tested on the restricted vocabulary.

Example::

    import zerochef as zc

    zc.configure(root="/data/zerochef")
    print(zc.paper.table2())            # trains whatever is missing, then prints the table

    # spread the runs of a table over several processes or GPUs, then aggregate:
    jobs = zc.paper.jobs("table2")
    for job in jobs[i::n]:              # process i of n
        job()
    print(zc.paper.table2(run=False))   # only reads saved results

Keyword arguments other than ``seeds``, ``models`` and ``run`` go to every experiment, e.g.
``zc.paper.table2(epochs=5)`` for a quick check (saved apart from the full runs) or
``device="cuda:1"``.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np

from . import experiments as ex
from .data.egoprocel import SUBSETS, get_subset, load_subset, window_labels
from .models import CAPACITY_WIDTHS, MODEL_NAMES, PAPER_CONFIGS
from .results import Result

#: Seeds of the paper.
SEEDS = (0, 1, 2)
#: Temporal modules, in the order of Table 2.
MODELS = ("mamba", "xlstm", "protas", "miniroad")
#: Fractions of the target training videos in Fig. 4.
FRACTIONS = (0.1, 0.25, 0.5, 0.75, 1.0)
FILTER = "mode_causal"
_METRIC_NAMES = {"frame_acc": "Acc", "edit": "Edit", "f1@10": "F1@10", "f1@25": "F1@25",
                 "f1@50": "F1@50", "seg_ratio": "Segments/GT"}


class Table:
    """A table of the paper: printed as Markdown, raw numbers in :attr:`values`."""

    def __init__(self, title: str, header: list[str], rows: list[list[str]], note: str = "",
                 values: dict | None = None):
        self.title, self.header, self.rows, self.note = title, header, rows, note
        #: raw numbers, keyed by row and column
        self.values = values or {}

    def __str__(self) -> str:
        lines = [f"**{self.title}**", "", "| " + " | ".join(self.header) + " |",
                 "|" + "|".join("---" for _ in self.header) + "|"]
        lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in self.rows]
        if self.note:
            lines += ["", self.note]
        return "\n".join(lines)

    def _repr_markdown_(self) -> str:
        return str(self)

    def __repr__(self) -> str:
        return str(self)


# ------------------------------------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------------------------------------
def _ensure(jobs: Iterable[ex.Job], run: bool) -> None:
    missing = [j for j in jobs if not j.done()]
    if missing and not run:
        raise RuntimeError(f"{len(missing)} experiments have no saved result (first: "
                           f"{missing[0].name}); call with run=True")
    for i, j in enumerate(missing):
        print(f"[{i + 1}/{len(missing)}]", end=" ")
        j()


_LOADED: dict[tuple[Path, float], Result] = {}


def _result(job: ex.Job) -> Result:
    if not job.path.exists():
        return job()
    key = (job.path, job.path.stat().st_mtime)
    if key not in _LOADED:
        _LOADED[key] = Result.load(job.path)
    return _LOADED[key]


def _subset_value(job: ex.Job, subset: str, metric: str, filter: str = FILTER,
                  text: str = "original") -> float:
    """Value of one subset in one result: generalists use the restricted vocabulary."""
    res = _result(job)
    by = res.summary(filter=filter, text=text, by="subset")
    return by[get_subset(subset).union_key][metric]


def _rephrased_value(job: ex.Job, subset: str, metric: str, filter: str = FILTER) -> float:
    """Mean over the three rephrased vocabularies."""
    return float(np.mean([_subset_value(job, subset, metric, filter, r) for r in ex.REPHRASINGS]))


def _over_subsets(value: Callable[[str], float]) -> float:
    return float(np.mean([value(s) for s in SUBSETS]))


def _mean_std(per_seed: list[float]) -> tuple[float, float]:
    m = float(np.mean(per_seed))
    s = float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else float("nan")
    return m, s


def _fmt(m: float, s: float | None = None) -> str:
    if s is None or s != s:
        return f"{m:.1f}"
    return f"{m:.1f}±{s:.1f}"


# ------------------------------------------------------------------------------------------------
# Table 1
# ------------------------------------------------------------------------------------------------
def table1(label_at: str = "center") -> Table:
    """Statistics of the six subsets: videos, key-steps and share of background windows.

    The background share is the mean over videos of the fraction of feature windows with no
    key-step in progress, on the full length of each video (from its feature file).
    ``label_at="center"`` labels each window at its central frame, as for the published table;
    ``"end"`` uses the causal labelling of training.
    """
    paths = ex.paths()
    rows, values = [], {}
    for key, s in SUBSETS.items():
        d = load_subset(key, paths.annotations)
        shares = []
        for v, segs in d["videos"].items():
            f = paths.features / f"{v}.npy"
            if not f.exists():
                continue
            W = np.load(f, mmap_mode="r").shape[0]
            y = window_labels(segs, W, 4, 1, s.frame_sample, s.fps, label_at)
            shares.append(100 * float((y == 0).mean()))
        values[s.name] = {"videos": len(shares), "key_steps": len(d["classes"]) - 1,
                          "background": float(np.mean(shares)) if shares else float("nan")}
    for name, v in sorted(values.items(), key=lambda kv: -kv[1]["background"]):
        rows.append([name, v["videos"], v["key_steps"], f"{v['background']:.1f}%"])
    return Table("Table 1: statistics of the six subsets", ["Subset", "Videos", "Key-steps",
                 "Background"], rows, values=values)


# ------------------------------------------------------------------------------------------------
# Table 2
# ------------------------------------------------------------------------------------------------
def table2_jobs(seeds=SEEDS, models=MODELS, **overrides) -> list[ex.Job]:
    jobs = [ex.cosine_match_job(s) for s in SUBSETS]
    for seed in seeds:
        for model in models:
            for head in ("linear", "text"):
                jobs += [ex.specialist_job(s, model, head, seed, **overrides) for s in SUBSETS]
                jobs.append(ex.generalist_job(model, head, seed, **overrides))
    return jobs


def table2(seeds=SEEDS, models=MODELS, run: bool = True, **overrides) -> Table:
    """Open vs. closed vocabulary, specialists and generalists, with and without the causal mode
    filter: Acc, Edit and F1@50, mean over six subsets and seeds."""
    _ensure(table2_jobs(seeds, models, **overrides), run)
    metrics = ("frame_acc", "edit", "f1@50")
    header = [""] + [f"{flt} / {setting} {_METRIC_NAMES[m]}"
                     for flt in ("No filter", "Mode filter")
                     for setting in ("Specialists", "Generalists") for m in metrics]
    rows, values = [], {}
    for model in models:
        for head, label in (("linear", "Closed voc."), ("text", "Open voc.")):
            cells = []
            for flt in ("none", FILTER):
                for setting in ("spec", "gen"):
                    for m in metrics:
                        per_seed = []
                        for seed in seeds:
                            if setting == "spec":
                                per_seed.append(_over_subsets(lambda s: _subset_value(
                                    ex.specialist_job(s, model, head, seed, **overrides), s, m,
                                    flt)))
                            else:
                                job = ex.generalist_job(model, head, seed, **overrides)
                                per_seed.append(_over_subsets(lambda s: _subset_value(job, s, m, flt)))
                        mean, std = _mean_std(per_seed)
                        values[(model, head, flt, setting, m)] = (mean, std)
                        cells.append(_fmt(mean, std))
            rows.append([f"{MODEL_NAMES[model]}, {label}"] + cells)
    cells = []
    for flt in ("none", FILTER):
        for _setting in ("spec", "gen"):
            for m in metrics:
                v = _over_subsets(lambda s: _subset_value(ex.cosine_match_job(s), s, m, flt))
                values[("cosine-match", flt, m)] = v
                cells.append(_fmt(v))
    rows.append(["Cosine-match"] + cells)
    return Table("Table 2: open vs. closed vocabulary", header, rows,
                 "Mean over six subsets; ±: standard deviation across seeds.", values)


def fragmentation(seeds=SEEDS, models=MODELS, run: bool = True, **overrides) -> Table:
    """Predicted segments per ground-truth segment (background included), open-vocabulary
    specialists without filter, and the edit gained by the mode filter (Sec. 5.1)."""
    jobs = [ex.specialist_job(s, m, "text", seed, **overrides)
            for seed in seeds for m in models for s in SUBSETS]
    _ensure(jobs, run)
    rows, values = [], {}
    for model in models:
        def val(metric, flt):
            return float(np.mean([_over_subsets(lambda s: _subset_value(
                ex.specialist_job(s, model, "text", seed, **overrides), s, metric, flt))
                for seed in seeds]))
        ratio = val("seg_ratio", "none")
        gain = val("edit", FILTER) - val("edit", "none")
        values[model] = {"seg_ratio": ratio, "edit_gain": gain}
        rows.append([MODEL_NAMES[model], f"{ratio:.2f}", f"{gain:+.1f}"])
    return Table("Fragmentation of the open-vocabulary specialists",
                 ["", "Segments per GT segment (no filter)", "Edit gain of the mode filter"],
                 rows, values=values)


# ------------------------------------------------------------------------------------------------
# Table 3
# ------------------------------------------------------------------------------------------------
def table3_jobs(seeds=SEEDS, models=MODELS, **overrides) -> list[ex.Job]:
    return [ex.generalist_job(model, "text", seed, hidden=w, **overrides)
            for seed in seeds for model in models for w in CAPACITY_WIDTHS[model].values()]


def table3(seeds=SEEDS, models=MODELS, run: bool = True, **overrides) -> Table:
    """Matched capacity: generalists at three parameter budgets (only the width changes),
    restricted vocabulary, mode filter. ◦ marks the default configuration."""
    _ensure(table3_jobs(seeds, models, **overrides), run)
    budgets = ("S", "M", "L")
    header = [""] + [f"{b} {m}" for b in budgets for m in ("Acc", "Edit")]
    rows, values = [], {}
    for model in models:
        cells = []
        for b in budgets:
            w = CAPACITY_WIDTHS[model].get(b)
            if w is None:
                cells += ["–", "–"]
                continue
            mark = "◦" if w == PAPER_CONFIGS[model]["hidden"] else ""
            for m in ("frame_acc", "edit"):
                per_seed = [_over_subsets(lambda s: _subset_value(
                    ex.generalist_job(model, "text", seed, hidden=w, **overrides), s, m))
                    for seed in seeds]
                mean, std = _mean_std(per_seed)
                values[(model, b, m)] = (mean, std)
                cells.append(_fmt(mean, std) + mark)
        rows.append([MODEL_NAMES[model]] + cells)
    return Table("Table 3: matched capacity (generalists)", header, rows,
                 "Widths: " + "; ".join(f"{MODEL_NAMES[m]} {CAPACITY_WIDTHS[m]}" for m in models),
                 values)


# ------------------------------------------------------------------------------------------------
# Table 4
# ------------------------------------------------------------------------------------------------
def table4_jobs(seeds=SEEDS, models=MODELS, **overrides) -> list[ex.Job]:
    jobs = [ex.cosine_match_job(s) for s in SUBSETS]
    for seed in seeds:
        for model in models:
            for s in SUBSETS:
                # the LODO job first: fine-tuning starts from its model
                jobs += [ex.lodo_job(s, model, seed, **overrides),
                         ex.finetune_job(s, 0.1, model, seed, **overrides),
                         ex.specialist_job(s, model, "text", seed, **overrides)]
    return jobs


def table4(seeds=SEEDS, models=MODELS, by_subset_model: str = "miniroad",
           run: bool = True, **overrides) -> Table:
    """Zero-shot transfer (LODO), LODO + 10% of the target videos, and the specialist, against
    cosine-match: Acc and Edit, mean over seeds (standard deviations omitted). The lower block
    breaks one module down by held-out subset."""
    jobs = table4_jobs(seeds, models, **overrides)
    if by_subset_model not in models:
        jobs += table4_jobs(seeds, (by_subset_model,), **overrides)
    _ensure(jobs, run)
    columns = {
        "Cosine-match": lambda s, seed, model: ex.cosine_match_job(s),
        "LODO": lambda s, seed, model: ex.lodo_job(s, model, seed, **overrides),
        "LODO + 10%": lambda s, seed, model: ex.finetune_job(s, 0.1, model, seed, **overrides),
        "Specialist": lambda s, seed, model: ex.specialist_job(s, model, "text", seed,
                                                               **overrides),
    }
    header = [""] + [f"{c} {m}" for c in columns for m in ("Acc", "Edit")]
    rows, values = [["*Mean over the six subsets*"] + [""] * 8], {}
    for model in models:
        cells = []
        for c, job in columns.items():
            for m in ("frame_acc", "edit"):
                v = float(np.mean([_over_subsets(lambda s: _subset_value(job(s, seed, model), s, m))
                                   for seed in seeds]))
                values[(model, c, m)] = v
                cells.append(_fmt(v))
        rows.append([MODEL_NAMES[model]] + cells)
    rows.append([f"*{MODEL_NAMES[by_subset_model]}, by held-out subset*"] + [""] * 8)
    for key, s in SUBSETS.items():
        cells = []
        for c, job in columns.items():
            for m in ("frame_acc", "edit"):
                v = float(np.mean([_subset_value(job(key, seed, by_subset_model), key, m)
                                   for seed in seeds]))
                values[(by_subset_model, s.name, c, m)] = v
                cells.append(_fmt(v))
        rows.append([s.name] + cells)
    return Table("Table 4: zero-shot transfer (LODO)", header, rows,
                 "Causal mode filter, mean over seeds.", values)


def lodo_recovery(seeds=SEEDS, models=MODELS, run: bool = True, **overrides) -> Table:
    """LODO edit as a share of the specialist edit: for each seed the six-subset averages are
    divided, then mean ± standard deviation across seeds."""
    _ensure([j for seed in seeds for m in models for s in SUBSETS
             for j in (ex.lodo_job(s, m, seed, **overrides),
                       ex.specialist_job(s, m, "text", seed, **overrides))], run)
    rows, values = [], {}
    for model in models:
        rec = []
        for seed in seeds:
            lodo = _over_subsets(lambda s: _subset_value(
                ex.lodo_job(s, model, seed, **overrides), s, "edit"))
            spec = _over_subsets(lambda s: _subset_value(
                ex.specialist_job(s, model, "text", seed, **overrides), s, "edit"))
            rec.append(100 * lodo / spec)
        mean, std = _mean_std(rec)
        values[model] = (mean, std)
        rows.append([MODEL_NAMES[model], f"{mean:.0f}% ± {std:.0f}"])
    return Table("LODO edit as a share of the specialist edit", ["", "Recovery"], rows,
                 values=values)


# ------------------------------------------------------------------------------------------------
# Table 5
# ------------------------------------------------------------------------------------------------
def table5_jobs(seeds=SEEDS, model: str = "miniroad", **overrides) -> list[ex.Job]:
    jobs = []
    for seed in seeds:
        for augment in (False, True):
            jobs += [ex.specialist_job(s, model, "text", seed, augment=augment, rephrasings=True,
                                       **overrides) for s in SUBSETS]
            jobs.append(ex.generalist_job(model, "text", seed, augment=augment, rephrasings=True,
                                          **overrides))
        jobs += [ex.lodo_job(s, model, seed, rephrasings=True, **overrides) for s in SUBSETS]
    return jobs


def table5(seeds=SEEDS, model: str = "miniroad", run: bool = True, **overrides) -> Table:
    """Rephrased key-steps: the same trained models tested with the original and with three
    rephrased vocabularies, with standard training and with paraphrase augmentation.
    Δ: change in edit from the original, before rounding."""
    _ensure(table5_jobs(seeds, model, **overrides), run)
    regimes = {
        "Specialists": lambda s, seed, aug: ex.specialist_job(
            s, model, "text", seed, augment=aug, rephrasings=True, **overrides),
        "Generalist": lambda s, seed, aug: ex.generalist_job(
            model, "text", seed, augment=aug, rephrasings=True, **overrides),
        "LODO": lambda s, seed, aug: ex.lodo_job(s, model, seed, rephrasings=True, **overrides),
    }
    header = [""] + [f"{t} {v} {m}" for t in ("Standard", "Augmentation")
                     for v in ("Original", "Rephrased") for m in ("Acc", "Edit")]
    rows, values = [], {}
    for name, job in regimes.items():
        cells = []
        for aug in (False, True):
            if aug and name == "LODO":
                cells += ["–"] * 4
                continue
            stats = {}
            for kind in ("original", "rephrased"):
                for m in ("frame_acc", "edit"):
                    per_seed = []
                    for seed in seeds:
                        if kind == "original":
                            per_seed.append(_over_subsets(
                                lambda s: _subset_value(job(s, seed, aug), s, m)))
                        else:
                            per_seed.append(_over_subsets(
                                lambda s: _rephrased_value(job(s, seed, aug), s, m)))
                    stats[(kind, m)] = _mean_std(per_seed)
            delta = stats[("rephrased", "edit")][0] - stats[("original", "edit")][0]
            values[(name, aug)] = {**{f"{k}_{m}": v for (k, m), v in stats.items()}, "delta": delta}
            cells += [_fmt(*stats[("original", "frame_acc")]), _fmt(*stats[("original", "edit")]),
                      _fmt(*stats[("rephrased", "frame_acc")]),
                      _fmt(*stats[("rephrased", "edit")]) + f" ({delta:+.1f})"]
        rows.append([name] + cells)
    return Table(f"Table 5: rephrased key-steps ({MODEL_NAMES[model]})", header, rows,
                 "Mean over six subsets, three rephrasings and seeds.", values)


# ------------------------------------------------------------------------------------------------
# Figure 4
# ------------------------------------------------------------------------------------------------
_VARIANTS = ("Specialist, open voc.", "Specialist, closed voc.", "Generalist, fine-tuned",
             "Generalist, joint")


def _figure4_job(variant: str, s: str, model: str, seed: int, f: float, overrides: dict) -> ex.Job:
    o = overrides
    full = f >= 1.0
    if variant == "Specialist, open voc.":
        return (ex.specialist_job(s, model, "text", seed, **o) if full else
                ex.specialist_job(s, model, "text", seed, fraction=f, rephrasings=False, **o))
    if variant == "Specialist, closed voc.":
        return (ex.specialist_job(s, model, "linear", seed, **o) if full else
                ex.specialist_job(s, model, "linear", seed, fraction=f, **o))
    if variant == "Generalist, fine-tuned":
        return ex.finetune_job(s, f, model, seed, **o)
    return (ex.generalist_job(model, "text", seed, **o) if full else
            ex.generalist_job(model, "text", seed, fraction=f, fraction_subset=s,
                              rephrasings=False, **o))


def figure4_jobs(seeds=SEEDS, models=("mamba", "miniroad"), **overrides) -> list[ex.Job]:
    return [_figure4_job(v, s, m, seed, f, overrides) for seed in seeds for m in models
            for f in FRACTIONS for v in _VARIANTS for s in SUBSETS]


def figure4(seeds=SEEDS, models=("mamba", "miniroad"), run: bool = True,
            plot: str | Path | None = None, **overrides) -> Table:
    """Learning from few target videos: Edit against the fraction of target training videos for
    the four variants, mean over six subsets and seeds (mode filter). At 100% the specialists
    and the joint generalist are the models of Table 2. With ``plot``, the figure is also saved
    to that file (needs matplotlib)."""
    _ensure(figure4_jobs(seeds, models, **overrides), run)
    header = ["", ""] + [f"{int(f * 100)}%" for f in FRACTIONS]
    rows, values = [], {}
    for model in models:
        for v in _VARIANTS:
            cells = []
            for f in FRACTIONS:
                val = float(np.mean([_over_subsets(lambda s: _subset_value(
                    _figure4_job(v, s, model, seed, f, overrides), s, "edit"))
                    for seed in seeds]))
                values[(model, v, f)] = val
                cells.append(_fmt(val))
            rows.append([MODEL_NAMES[model], v] + cells)
    if plot is not None:
        _plot_figure4(values, models, plot)
    return Table("Figure 4: edit vs. fraction of target training videos", header, rows,
                 "Mean over six subsets and seeds, causal mode filter.", values)


def _plot_figure4(values: dict, models, path: str | Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(models), figsize=(5.5 * len(models), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    x = np.arange(len(FRACTIONS))
    width = 0.25
    for ax, model in zip(axes, models):
        base = np.array([values[(model, _VARIANTS[0], f)] for f in FRACTIONS])
        ax.plot(x, base, "-o", color="#1f5fa8", label=_VARIANTS[0], zorder=3)
        for i, v in enumerate(_VARIANTS[1:]):
            vals = np.array([values[(model, v, f)] for f in FRACTIONS])
            ax.bar(x + (i - 1) * width, vals - base, width, bottom=base, label=v, alpha=0.8)
        ax.set_xticks(x, [f"{int(f * 100)}%" for f in FRACTIONS])
        ax.set_title(MODEL_NAMES[model])
        ax.set_xlabel("Target training videos")
    axes[0].set_ylabel("Edit score")
    axes[0].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------
# everything
# ------------------------------------------------------------------------------------------------
_JOBS = {"table2": table2_jobs, "table3": table3_jobs, "table4": table4_jobs,
         "table5": table5_jobs, "figure4": figure4_jobs}


def jobs(*names: str, seeds=SEEDS, **overrides) -> list[ex.Job]:
    """The experiments behind some tables (``"table2"``, ``"table3"``, ``"table4"``,
    ``"table5"``, ``"figure4"``; all of them by default), without duplicates.

    Each :class:`~zerochef.experiments.Job` is callable and saves its result, so the list can
    be split across processes. The LODO jobs come first: fine-tuning starts from their models
    (and trains them itself if they are missing), so when splitting the list, let the LODO jobs
    finish before starting the others."""
    names = names or tuple(_JOBS)
    out, seen = [], set()
    for n in names:
        for j in _JOBS[n](seeds, **overrides):
            if j.path not in seen:
                seen.add(j.path)
                out.append(j)
    return sorted(out, key=lambda j: not j.name.startswith("lodo"))


def reproduce(seeds=SEEDS, run: bool = True, figure: str | Path | None = "figure4.png",
              **overrides) -> None:
    """Print every table of the paper (training whatever is missing) and save Figure 4."""
    print(table1(), "\n")
    print(table2(seeds, run=run, **overrides), "\n")
    print(fragmentation(seeds, run=run, **overrides), "\n")
    print(table3(seeds, run=run, **overrides), "\n")
    print(table4(seeds, run=run, **overrides), "\n")
    print(lodo_recovery(seeds, run=run, **overrides), "\n")
    print(table5(seeds, run=run, **overrides), "\n")
    print(figure4(seeds, run=run, plot=figure, **overrides))
