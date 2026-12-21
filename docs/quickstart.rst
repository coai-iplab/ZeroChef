Quickstart
==========

Once the data is in place (:doc:`data`), every experiment is one function call. Each call trains
over three folds, tests on the held-out videos, saves the result in ``runs/`` and returns it; a
second call with the same arguments loads the saved result instead of training again.

.. code-block:: python

   import zerochef as zc

   zc.configure(root="/data/zerochef")

   # a specialist: MiniROAD trained and tested on EGTEA Gaze+, open vocabulary, seed 0
   r = zc.specialist("egtea", model="miniroad", head="text", seed=0)

   r.summary()                      # causal mode filter: {'frame_acc', 'edit', 'f1@10', 'f1@25', 'f1@50', 'seg_ratio'}
   r.summary(filter="none")         # without the filter
   r.summary(by="recipe")           # one row per recipe
   r.summary(text="rephrased1")     # the same model, tested with rephrased key-steps

   # the generalist: one model on the six subsets, tested on each subset's own key-steps
   g = zc.generalist(model="miniroad", seed=0)
   g.summary(by="subset")

   # zero-shot transfer: trained on five subsets, tested on PC Assembly, never seen
   z = zc.lodo("pc_assembly", model="miniroad", seed=0)

   # ... and fine-tuned on 10% of its training videos
   f = zc.finetune("pc_assembly", 0.1, model="miniroad", seed=0)

   # the training-free baseline
   c = zc.cosine_match("pc_assembly")

Models are ``"xlstm"``, ``"mamba"``, ``"miniroad"`` and ``"protas"`` (ProTAS-B), each in the
configuration of the paper. Any training setting can be changed with a keyword argument, which
also changes the name of the saved result, so it never mixes with the runs of the paper:

.. code-block:: python

   zc.specialist("meccano", model="protas", epochs=50, lr=1e-4)
   zc.generalist(model="mamba", hidden=320)                  # a narrower model (Table 3)
   zc.specialist("egtea", device="cuda:1")

The tables of the paper are built the same way, from the experiments they need:

.. code-block:: python

   print(zc.paper.table2())

``examples/quickstart.py`` runs one experiment of each kind and prints them side by side.
