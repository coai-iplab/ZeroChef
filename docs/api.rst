API reference
=============

Experiments
-----------

.. automodule:: zerochef.experiments
   :members: configure, paths, Paths, check_data, subsets, specialist, generalist, lodo,
             lodo_checkpoint, finetune, cosine_match, specialist_job, generalist_job, lodo_job,
             finetune_job, cosine_match_job, Job, REPHRASINGS, PARAPHRASES

Results
-------

.. automodule:: zerochef.results

Tables of the paper
-------------------

.. automodule:: zerochef.paper

Data preparation
----------------

.. automodule:: zerochef.features
   :members: EXTRACTION, FEATURE_STEP, extract_features, encode_vocabularies

.. automodule:: zerochef.features.egovideo

.. automodule:: zerochef.features.egovideo_patch
   :members: apply_patch

.. automodule:: zerochef.features.video_io

Data
----

.. automodule:: zerochef.data.egoprocel

.. automodule:: zerochef.data.text_embeddings

.. automodule:: zerochef.data.dataset

Prompts
-------

.. automodule:: zerochef.prompts.builder

.. automodule:: zerochef.prompts.rephrasings
   :members:
   :no-value:

Training
--------

.. automodule:: zerochef.training.config

.. automodule:: zerochef.training.trainer

.. automodule:: zerochef.training.losses

.. automodule:: zerochef.training.checkpoint

Inference and evaluation
------------------------

.. automodule:: zerochef.inference.temporal

.. automodule:: zerochef.evaluation.metrics

.. automodule:: zerochef.evaluation.evaluate

.. automodule:: zerochef.evaluation.transfer

Models
------

.. automodule:: zerochef.models

.. automodule:: zerochef.models.heads

.. automodule:: zerochef.models.xlstm

.. automodule:: zerochef.models.mamba

.. automodule:: zerochef.models.miniroad

.. automodule:: zerochef.models.protas
