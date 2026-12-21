Experiments
===========

The five settings of the paper are five functions. All of them train the temporal module of
:doc:`protocol` over the same three folds of videos, and return a :class:`zerochef.Result`.

Specialist
----------

:func:`zerochef.specialist` trains on one subset and tests on the held-out videos of the same
subset, with its own vocabulary. ``head="text"`` is the open-vocabulary model, whose classifier is
the frozen text embeddings of the key-steps; ``head="linear"`` is the closed-vocabulary baseline,
where a linear layer trained with the rest of the model replaces them.

Generalist
----------

:func:`zerochef.generalist` trains one model on the union of the six subsets (126 key-steps plus
the background). Each test video is evaluated twice from the same probabilities: over the whole
vocabulary (``vocab="full"``), and over the key-steps of its own subset plus the background, with
the probabilities of the other classes removed and the rest renormalised (``vocab="restricted"``),
which is what the paper reports. ``fraction`` and ``fraction_subset`` keep only part of the
training videos of one subset (the *joint* model of Figure 4).

Zero-shot transfer (LODO)
-------------------------

:func:`zerochef.lodo` holds one subset out: it trains on the union of the other five, keeps the
model of the fold with the best test Edit on those five, and tests it on every video of the
held-out subset, whose key-steps it has never seen, with that subset's vocabulary. The model is
saved (:func:`zerochef.lodo_checkpoint`) and reused by :func:`zerochef.finetune`, which trains it
further on a fraction of the training videos of the held-out subset, over the same folds as the
specialist.

Cosine-match
------------

:func:`zerochef.cosine_match` needs no training: every feature takes the class whose text
embedding has the highest cosine similarity with it. It is tested on every video of a subset.

Options
-------

``fraction``
   Train on this fraction of the training videos of every fold (Figure 4). The videos kept are
   the same for every model with the same seed.

``augment``
   Paraphrase augmentation (Table 5): at each training step every class takes at random one of
   five phrasings, its original or one of the four of ``<name>_paraphrase{1..4}.npz``.

``rephrasings``
   Also test the model with the three rephrased vocabularies (``None``: when their files exist;
   ``True``: required; ``False``: never). The model is the same; only the text embeddings change.

``**overrides``
   Any field of the configuration (:class:`zerochef.TrainConfig` and its sections), by name:
   ``epochs``, ``lr``, ``hidden``, ``n_layers``, ``dropout``, ``seq_len``, ``kernel``, ...

``device``, ``force``
   Where to train, and whether to train again even if a saved result exists.

Results
-------

A :class:`zerochef.Result` keeps the metrics of every test video (``result.records``), for each
filter (``"none"`` and ``"mode_causal"``), vocabulary (``"original"`` or a rephrasing) and, for
the generalist, support (``"full"`` or ``"restricted"``). :meth:`~zerochef.Result.summary`
aggregates them as the paper does: over the test videos of each fold, then over folds (over all
videos for zero-shot transfer and cosine-match). The result also holds the configuration, the
number of videos and the best epoch of each fold, and the training time.

Results are JSON files under ``runs/``, named after the setting, the model and every argument
that differs from the paper (``runs/specialist/egtea/miniroad-text-s0.json``). Each experiment is
also available as a :class:`zerochef.Job` (``zc.specialist_job(...)``), which names its result
file without running anything: lists of jobs can be split across processes or GPUs, see
:doc:`paper`.
