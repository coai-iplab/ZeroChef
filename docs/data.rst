Data preparation
================

ZeroChef uses the six subsets of `EgoProceL <https://sid2697.github.io/egoprocel/>`_ and their
key-step annotations. The annotations of the six subsets are in the
`annotations/ <https://github.com/coai-iplab/ZeroChef/tree/main/annotations>`_ folder of the
repository: copy it into ``<root>/annotations/``. Download the videos from their original sources,
then compute the features and the vocabulary files with this package.
Everything lives in one data folder, given to :func:`zerochef.configure`:

.. code-block:: text

   <root>/
     annotations/        EgoProceL key-step annotations (CSV)
     features/           one <video>.npy per video, written by zc.features.extract_features
     text/               vocabulary files, written by zc.features.encode_vocabularies
     runs/               results and checkpoints, written by the experiments

The folders can also be set one by one (``zc.configure(annotations=..., features=...)``) or with
the environment variables ``ZEROCHEF_ROOT``, ``ZEROCHEF_ANNOTATIONS``, ``ZEROCHEF_FEATURES``,
``ZEROCHEF_TEXT`` and ``ZEROCHEF_RUNS``.

Subsets
-------

==================  ======  ======================================================================================
Subset              Videos  Videos from
==================  ======  ======================================================================================
EGTEA Gaze+             86  `EGTEA Gaze+ <https://arxiv.org/abs/2006.00626>`_
CMU-MMAC               162  `CMU-MMAC <https://www.ri.cmu.edu/project/multimodal-data-collection>`_ (egocentric camera)
MECCANO                 17  `MECCANO <https://iplab.dmi.unict.it/MECCANO/>`_
EPIC-Tents              29  `EPIC-Tents <https://data.bris.ac.uk/data/dataset/2ite3tu1u53n42hjfh3886sa86>`_
PC Assembly             14  `EgoProceL <https://sid2697.github.io/egoprocel/>`_
PC Disassembly          15  `EgoProceL <https://sid2697.github.io/egoprocel/>`_
==================  ======  ======================================================================================

Annotations
-----------

Each video has one CSV file with one key-step per line, ``start,end,<n>. <description>``, times
in seconds. The loaders expect this layout under ``annotations/``:

.. code-block:: text

   annotations/
     EGTEA_GAZE++/annotation/<Recipe>/<video>.csv
     CMU_Kitchens/<Recipe>/<Subject>_Video/<camera>.csv     # only camera 7150991 is used
     MECCANO/<video>.csv
     pc_assembly/<video>.csv
     pc_disassembly/<video>.csv
     epic_tent/<video>.csv

Descriptions of the same key-step that differ by a typo are merged into one class (majority
name, word overlap of at least 0.6); segments of zero or negative length are dropped. The video
name (the CSV file name without ``.csv``) is the key that matches annotations and features, so
the feature file of every video must have the same name: ``01.tent.090617.gopro.csv`` and
``01.tent.090617.gopro.npy``.

Check what is in place at any time:

.. code-block:: python

   import zerochef as zc
   zc.configure(root="/data/zerochef")
   zc.check_data()

EgoVideo
--------

Features and text embeddings come from `EgoVideo <https://github.com/OpenGVLab/EgoVideo>`_, used
frozen. Clone the repository, download its checkpoint ``ckpt_4frames.pth``, and apply the patch
that ships with this package (in the extraction environment, see :doc:`installation`):

.. code-block:: python

   import zerochef as zc
   zc.features.apply_patch("/opt/EgoVideo")      # the root of the cloned repository

The patch makes flash-attention optional (the model falls back to its non-fused layers: slower,
same weights and outputs), reads the BERT configuration from the repository instead of a path of
the authors' cluster, and fixes a name clash with ``logging``. The weights and tokenizer of
``bert-large-uncased`` are downloaded from the Hugging Face hub, or read from the folder in
``$EGOVIDEO_BERT`` when it is set (useful offline); the EgoVideo checkpoint then overwrites the
weights.

Features
--------

Every video gets one feature every 2/3 s, computed by the video tower on that frame and the
three preceding ones (4 frames, 2 s of video, ending at the frame). The frames are resized to 224
pixels on the short side and centre-cropped.

.. code-block:: python

   zc.features.extract_features("egtea", "/videos/EGTEA", ckpt=CKPT, egovideo_root="/opt/EgoVideo/backbone")

The settings of each subset are in :data:`zerochef.features.EXTRACTION`:

* EGTEA Gaze+ (24 fps), CMU-MMAC (30 fps) and MECCANO (12 fps) take every 16th, 20th and 8th
  frame. For CMU-MMAC only the videos of the egocentric camera (``*7150991*.avi``) are read.
* PC Assembly, PC Disassembly and EPIC-Tents compute the step per video, ``round(2/3 * fps)``
  frames. The PC videos drop the ``-NNN`` suffix of their file names, so that they match the
  annotation files.
* EPIC-Tents is read with ``ffmpeg`` (version 7 or later) instead of OpenCV: its GoPro files
  contain corrupted packets at which OpenCV stops, while ``ffmpeg -err_detect ignore_err`` skips
  them. The frames selected are the same.

A video whose decoding stops early (fewer than half the expected windows) is not saved; run the
function again to retry it. Videos already extracted are skipped, so an interrupted extraction can
be restarted. ``examples/prepare_data.py`` extracts all subsets in one go.

Vocabularies
------------

Each key-step becomes a gerund phrase ("3. Beat the eggs" → "beating the eggs"), placed in two or
three templates ("a first-person view of someone beating the eggs", "a close-up video of a person
beating the eggs" and, for the two cooking subsets, "egocentric footage of hands beating the eggs
in a kitchen"). The embeddings of the templates are normalised, averaged and normalised again. The
background is the phrase "doing nothing".

.. code-block:: python

   zc.features.encode_vocabularies(ckpt=CKPT, egovideo_root="/opt/EgoVideo/backbone")

writes, in ``text/``:

* ``<subset>.npz`` for each subset, and ``union.npz`` with the 126 key-steps of the six subsets
  plus the background;
* ``<subset>_rephrased{1,2,3}.npz`` and ``union_rephrased{1,2,3}.npz``: the same classes with
  each key-step replaced by one of three rephrasings (Table 5), from
  :data:`zerochef.prompts.REPHRASINGS`;
* ``<subset>_paraphrase{1,2,3,4}.npz`` and ``union_paraphrase{1,2,3,4}.npz``: four more phrasings
  used only to train with paraphrase augmentation, from
  :data:`zerochef.prompts.TRAINING_PHRASINGS`.

A vocabulary file is a NumPy archive with ``classes`` (names, background first), ``embeds``
(``(C, 512)`` float32, unit norm) and ``logit_scale`` (14.2857, the temperature of EgoVideo).
Any other set of phrases can be encoded the same way with
:func:`zerochef.features.egovideo.encode_steps` and saved with
:func:`zerochef.data.save_text_embeddings`: this is how the vocabulary is changed at test time.
