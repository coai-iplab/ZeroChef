# Third-party code

The code of ZeroChef is released under the MIT licence (see [LICENSE](LICENSE)), except for the
parts below, which derive from the work of others and stay under the terms of their authors.

## MiniROAD: `zerochef/models/miniroad.py`

- Source: <https://github.com/jbistanbul/MiniROAD> (`model/rnn/rnn.py`), An et al., ICCV 2023.
- Licence: Apache-2.0, as declared in the README of the repository. Full text in
  [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt).
- Changes: only the architecture is taken, rewritten as a single module with configurable sizes and
  an output of the size of the text embeddings. Loss and training protocol are those of ZeroChef.

## ProTAS: `zerochef/models/protas.py`

- Source: <https://github.com/Yuhan-Shen/ProTAS> (`model.py`), Shen and Elhamifar, CVPR 2024.
- Licence: none is declared in the repository, so the rights stay with its authors. The MIT licence
  of ZeroChef does **not** cover this file: ask the authors of ProTAS before reusing it.
- ProTAS builds on MS-TCN (<https://github.com/yabufarha/ms-tcn>), released under MIT with the
  Commons Clause, which does not allow selling the software. Full text in
  [LICENSES/MS-TCN.txt](LICENSES/MS-TCN.txt).
- Changes: the later stages take the predicted class embedding instead of the class probabilities;
  the task graph and the progress loss are not included.

## EgoVideo: the patch in `zerochef/features/egovideo_patch.py`

- Source: <https://github.com/OpenGVLab/EgoVideo>. EgoVideo itself is not distributed here; the
  patch quotes the few lines of `backbone/` that it changes.
- Licence: none is declared for `backbone/`, so the quoted lines stay with their authors.

## Data

Videos and annotations are not covered by the licence of the code: each dataset has its own terms.
