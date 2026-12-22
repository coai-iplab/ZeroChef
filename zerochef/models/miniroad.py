"""MiniROAD temporal module (An et al., ICCV 2023): a unidirectional GRU.

Transcribed from ``MROAD`` in the authors' repository (``model/rnn/rnn.py``): a linear projection
with LayerNorm, ReLU and dropout, a GRU, a ReLU and an output projection. The GRU is
unidirectional, hence causal. Only the architecture is taken; loss and training protocol are those
of ZeroChef.

The input embedding size is ``2 * hidden`` (the original configuration uses 2048 and 1024 on
2048-d features); with 512-d EgoVideo features and ``hidden=512`` the model has about 3.15M
parameters.

Derived from https://github.com/jbistanbul/MiniROAD (Apache-2.0), modified; see
THIRD_PARTY_NOTICES.md.
"""
from __future__ import annotations

import torch.nn as nn


class MiniROADModel(nn.Module):
    """Input ``(B, T, feat_dim)``, output ``(B, T, num_classes)``."""

    def __init__(self, feat_dim: int = 512, num_classes: int = 512, hidden: int = 512,
                 n_layers: int = 1, dropout: float = 0.2, embedding_dim: int | None = None):
        super().__init__()
        emb = embedding_dim if embedding_dim is not None else hidden * 2
        self.layer1 = nn.Sequential(
            nn.Linear(feat_dim, emb),
            nn.LayerNorm(emb),
            nn.ReLU(),
            nn.Dropout(p=dropout),
        )
        self.gru = nn.GRU(emb, hidden, n_layers, batch_first=True)
        self.relu = nn.ReLU()
        self.head = nn.Linear(hidden, num_classes)

    def get_features(self, x):
        ht, _ = self.gru(self.layer1(x))
        return self.relu(ht)

    def forward(self, x):
        return self.head(self.get_features(x))
