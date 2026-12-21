Installation
============

ZeroChef needs Python 3.10 or later and PyTorch. Clone the repository and install the package
with the extras you need:

.. code-block:: bash

   git clone https://github.com/coai-iplab/ZeroChef.git
   cd ZeroChef
   pip install -e ".[xlstm,mamba,plots]"

=============  =========================================================================
Extra          What it adds
=============  =========================================================================
(none)         MiniROAD and ProTAS, evaluation, cosine-match, the tables of the paper
``xlstm``      the xLSTM temporal module (``xlstm`` 2.0.5 and its dependencies)
``mamba``      the Mamba temporal module (``mamba_ssm`` 2.3.2, which compiles CUDA kernels
               at installation and needs ``nvcc``)
``features``   feature extraction with EgoVideo (see below)
``plots``      the plot of Figure 4 (matplotlib)
``test``       the tests (pytest)
``docs``       this documentation (Sphinx, Furo)
=============  =========================================================================

The versions pinned in the extras are those used for the paper.

Two environments
----------------

The text tower of EgoVideo is a BERT model written for ``transformers`` 4.29, which later
versions of ``transformers`` break. Since training needs no ``transformers`` at all, the simplest
setup is one environment for feature extraction and one for training:

.. code-block:: bash

   # extraction (run once)
   python -m venv .venv-extract && . .venv-extract/bin/activate
   pip install -e ".[features]"

   # training and evaluation
   python -m venv .venv && . .venv/bin/activate
   pip install -e ".[xlstm,mamba,plots]"

Both read and write the same data folder (:doc:`data`).

Tests
-----

The tests build a small synthetic copy of the data and run every experiment on it, on the CPU,
in a few minutes:

.. code-block:: bash

   pip install -e ".[test]"
   pytest
