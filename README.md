<h1 align="center">ZeroChef</h1>

<p align="center">
  <b>Benchmarking Open Vocabulary Online Temporal Action Segmentation in Egocentric Procedural Vision</b><br>
  Simone Battiato, Emanuele Galiano, Michela Maria Tasca, Antonino Furnari<br>
  University of Catania · VISAPP 2027
</p>

<p align="center">
  <a href="https://coai-iplab.github.io/ZeroChef/">Project page</a> ·
  <a href="https://coai-iplab.github.io/ZeroChef/docs/">Documentation</a>
</p>

---

ZeroChef is a benchmark for online open-vocabulary key-step segmentation of egocentric procedural videos: the key-steps are given as text at inference time, and every frame is labelled from the current and past frames only. Its diagnostic baseline couples a frozen video-language encoder with a lightweight causal temporal module and uses the key-step text embeddings as the classifier, so that a single trained model segments new procedures zero-shot. On six egocentric procedural datasets it performs on par with closed-vocabulary models.

This repository is the code of the paper behind a Python module, with
which every experiment can be run again. The EgoProceL key-step annotations of the six subsets are
in [`annotations/`](annotations); the videos come from their original sources, and the features are
computed with the code of this package.

## Installation

```bash
git clone https://github.com/coai-iplab/ZeroChef.git
cd ZeroChef
pip install -e ".[xlstm,mamba,plots]"
```

MiniROAD and ProTAS need only PyTorch; the `xlstm` and `mamba` extras add the other two temporal
modules (`mamba_ssm` compiles CUDA kernels and needs `nvcc`). Feature extraction with EgoVideo
needs `transformers` 4.29 and is best done in a separate environment (`pip install -e
".[features]"`): see [Installation](https://coai-iplab.github.io/ZeroChef/docs/installation.html).

## Data

```
<root>/
  annotations/   EgoProceL key-step annotations of the six subsets (CSV files)
  features/      one <video>.npy per video          <- zc.features.extract_features
  text/          vocabulary files                   <- zc.features.encode_vocabularies
  runs/          results and checkpoints            <- the experiments
```

Copy the [`annotations/`](annotations) folder of this repository into `<root>/annotations/` (the
annotations come from [EgoProceL](https://sid2697.github.io/egoprocel/)), download the videos
from the original datasets (EGTEA Gaze+, CMU-MMAC, MECCANO, EPIC-Tents, PC Assembly and PC
Disassembly), then extract the features and encode the vocabularies with
[EgoVideo](https://github.com/OpenGVLab/EgoVideo):

```python
import zerochef as zc

zc.configure(root="/data/zerochef")
zc.features.apply_patch("/opt/EgoVideo")                       # once, on the cloned repository
zc.features.extract_features("egtea", "/videos/EGTEA", ckpt=CKPT, egovideo_root="/opt/EgoVideo/backbone")
...                                                            # the other five subsets
zc.features.encode_vocabularies(ckpt=CKPT, egovideo_root="/opt/EgoVideo/backbone")
zc.check_data()
```

The folder layout, the settings of each subset and the patch are described in
[Data preparation](https://coai-iplab.github.io/ZeroChef/docs/data.html);
`examples/prepare_data.py` does all of it in one command.

## Running experiments

```python
import zerochef as zc

zc.configure(root="/data/zerochef")

r = zc.specialist("egtea", model="miniroad", seed=0)   # train and test on one subset (3 folds)
r.summary()                                           # Acc, Edit, F1@{10,25,50}, causal mode filter
r.summary(filter="none", by="recipe")

zc.generalist(model="miniroad", seed=0)               # one model on the six subsets
zc.lodo("pc_assembly", model="miniroad", seed=0)      # zero-shot transfer to an unseen subset
zc.finetune("pc_assembly", 0.1, model="miniroad")     # ... fine-tuned on 10% of its videos
zc.cosine_match("pc_assembly")                        # training-free baseline
```

Models are `"xlstm"`, `"mamba"`, `"miniroad"` and `"protas"` (ProTAS-B), in the configuration of
the paper; heads are `"text"` (open vocabulary) and `"linear"` (closed vocabulary). Results are
saved under `runs/` and loaded instead of recomputed when the same experiment is requested again.

## Reproducing the paper

```python
print(zc.paper.table2())                  # open vs. closed vocabulary, specialists and generalists
print(zc.paper.table3())                  # matched capacity
print(zc.paper.table4())                  # zero-shot transfer (LODO)
print(zc.paper.table5())                  # rephrased key-steps
zc.paper.figure4(plot="figure4.png")      # learning from few target videos
zc.paper.reproduce()                      # all of the above, and Table 1
```

Each function trains what is missing and aggregates as in the paper (mean over the six subsets,
then mean ± standard deviation over seeds 0, 1 and 2). To spread the experiments over several
GPUs, see `examples/reproduce_paper.py` and
[Reproducing the paper](https://coai-iplab.github.io/ZeroChef/docs/paper.html).

## Tests

```bash
pip install -e ".[test]"
pytest
```

The tests run every experiment on a small synthetic copy of the data, on the CPU.

## Citation

```bibtex
@inproceedings{battiato2027zerochef,
  title     = {{ZeroChef}: Benchmarking Open Vocabulary Online Temporal Action Segmentation in Egocentric Procedural Vision},
  author    = {Battiato, Simone and Galiano, Emanuele and Tasca, Michela Maria and Furnari, Antonino},
  booktitle = {Proceedings of the International Conference on Computer Vision Theory and Applications (VISAPP)},
  year      = {2027}
}
```

## Acknowledgements

ZeroChef builds on [EgoVideo](https://github.com/OpenGVLab/EgoVideo) for features and text
embeddings, and on the key-step annotations of [EgoProceL](https://sid2697.github.io/egoprocel/).
The MiniROAD and ProTAS temporal modules are transcribed from the repositories of their authors;
xLSTM and Mamba come from the `xlstm` and `mamba_ssm` packages.

## Licence

The code is released under the [MIT licence](LICENSE). The MiniROAD module (Apache-2.0), the ProTAS
module (no licence declared by its authors) and the EgoVideo patch keep the terms of their authors:
see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Videos and annotations have their own terms.
