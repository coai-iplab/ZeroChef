ZeroChef
========

ZeroChef is a benchmark for **online, open-vocabulary temporal action segmentation** of key-steps
in egocentric procedural videos. A frozen video-language encoder (EgoVideo) turns every video into
one feature every 2/3 s; a causal temporal module refines each feature with the past ones, and
labels it with the closest key-step description in the text space of the encoder. Because the
classifier is made of text embeddings, the vocabulary can change at test time without retraining.

This package is the code of the paper, behind a Python interface with which every experiment can
be run again:

.. code-block:: python

   import zerochef as zc

   zc.configure(root="/data/zerochef")                       # annotations/, features/, text/
   r = zc.specialist("egtea", model="miniroad", seed=0)      # train and test on EGTEA Gaze+
   print(r.summary())                                        # Acc, Edit, F1@{10,25,50}
   print(zc.paper.table2())                                  # a table of the paper

Nothing but code is distributed: the videos and the key-step annotations come from their
original sources, and the features are extracted with the code of this package.

.. toctree::
   :maxdepth: 2
   :caption: Guide

   installation
   data
   quickstart
   experiments
   protocol
   paper

.. toctree::
   :maxdepth: 2
   :caption: Reference

   api

Citation
--------

.. code-block:: bibtex

   @inproceedings{battiato2027zerochef,
     title     = {{ZeroChef}: Benchmarking Open Vocabulary Online Temporal Action Segmentation in Egocentric Procedural Vision},
     author    = {Battiato, Simone and Galiano, Emanuele and Tasca, Michela Maria and Furnari, Antonino},
     booktitle = {Proceedings of the International Conference on Computer Vision Theory and Applications (VISAPP)},
     year      = {2027}
   }
