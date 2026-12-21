"""Mamba temporal module (Gu and Dao, 2024), built on the official ``mamba-ssm`` package.

A linear input projection, a stack of pre-norm residual Mamba blocks, a final LayerNorm and a
linear output projection. Input ``(B, T, feat_dim)``, output ``(B, T, num_classes)``.
``mamba-ssm`` needs a CUDA GPU.
"""
import torch.nn as nn


class MambaBlock(nn.Module):
    def __init__(self, d_model: int, d_state: int = 16,
                 d_conv: int = 4, expand: int = 2, dropout: float = 0.3):
        super().__init__()
        from mamba_ssm import Mamba
        self.norm = nn.LayerNorm(d_model)
        self.ssm = Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return x + self.drop(self.ssm(self.norm(x)))


class MambaModel(nn.Module):
    def __init__(self, feat_dim: int = 512, num_classes: int = 512, hidden: int = 512,
                 n_layers: int = 4, d_state: int = 16, d_conv: int = 4,
                 expand: int = 2, dropout: float = 0.3):
        super().__init__()
        self.input_proj = nn.Linear(feat_dim, hidden)
        self.blocks = nn.ModuleList([
            MambaBlock(hidden, d_state=d_state, d_conv=d_conv, expand=expand, dropout=dropout)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, num_classes)

    def get_features(self, x):
        x = self.input_proj(x)
        for block in self.blocks:
            x = block(x)
        return self.norm(x)

    def forward(self, x):
        return self.head(self.get_features(x))
