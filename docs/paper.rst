Reproducing the paper
=====================

:mod:`zerochef.paper` has one function per table and figure. Each collects the experiments it
needs, runs those without a saved result, and aggregates them as in the paper: per seed, the mean
over the six subsets; then the mean and standard deviation (±) across seeds 0, 1 and 2. Unless
stated otherwise, results use the causal mode filter, and generalists the restricted vocabulary.

=====================================  ===================================================================
Function                               Content
=====================================  ===================================================================
:func:`~zerochef.paper.table1`         Videos, key-steps and share of background windows of each subset
:func:`~zerochef.paper.table2`         Open vs. closed vocabulary, specialists and generalists, with and
                                       without the mode filter, against cosine-match
:func:`~zerochef.paper.fragmentation`  Predicted segments per ground-truth segment, open-vocabulary
                                       specialists (Sec. 5.1)
:func:`~zerochef.paper.table3`         Generalists at three parameter budgets (only the width changes)
:func:`~zerochef.paper.table4`         Zero-shot transfer (LODO), LODO + 10% of the target videos and
                                       specialists, overall and by held-out subset
:func:`~zerochef.paper.lodo_recovery`  LODO Edit as a share of the specialist Edit
:func:`~zerochef.paper.table5`         MiniROAD tested with rephrased key-steps, with and without
                                       paraphrase augmentation
:func:`~zerochef.paper.figure4`        Edit against the fraction of training videos of the target subset
=====================================  ===================================================================

.. code-block:: python

   import zerochef as zc

   zc.configure(root="/data/zerochef")
   print(zc.paper.table2())                      # trains what is missing, then prints the table
   zc.paper.figure4(plot="figure4.png")          # also draws the figure
   zc.paper.reproduce()                          # everything

Each function returns a :class:`~zerochef.paper.Table`, which prints as Markdown and keeps the
raw numbers in ``table.values``. Experiments shared by several tables run once: the specialists of
Table 2 are also the 100% points of Figure 4 and the last column of Table 4.

Several GPUs
------------

:func:`zerochef.paper.jobs` lists the experiments behind some tables, as callable
:class:`~zerochef.Job` objects, LODO first. Run them in any order and in any number of processes,
then call the table functions with ``run=False`` to aggregate the saved results:

.. code-block:: python

   jobs = zc.paper.jobs("table2", "table4")
   for job in jobs[worker::n_workers]:
       job()

Fine-tuning starts from the LODO models (and trains them itself if they are missing), so let
the LODO jobs finish first. ``examples/reproduce_paper.py`` does this from the command line
(``--worker``, ``--workers``, ``--lodo-only``, ``--report``).

A quick check
-------------

Keyword arguments other than ``seeds``, ``models`` and ``run`` go to every experiment. With a
few epochs, a whole table runs in minutes, and its results are saved apart from the full runs:

.. code-block:: python

   zc.paper.table2(seeds=(0,), models=("miniroad",), epochs=5)

Notes
-----

* Table 1 labels windows at their centre (``label_at="center"``), as for the published numbers;
  ``zc.paper.table1(label_at="end")`` uses the causal labelling of training.
* In zero-shot transfer the model is tested with the geometry of its training windows (2/3 s at
  24 fps). For the two PC subsets the real step is 0.6673 s: their annotation times are rescaled
  by 1000/1001 when they are part of the union, not when they are tested as held-out subsets,
  as in the experiments of the paper.
