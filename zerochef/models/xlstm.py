"""xLSTM temporal module (Beck et al., NeurIPS 2024), built on the official ``xlstm`` package.

A linear input projection, a stack of causal mLSTM blocks and a linear output projection.
Input ``(B, T, feat_dim)``, output ``(B, T, num_classes)``: with the text head ``num_classes`` is
the embedding size ``d`` and the output is a refined video embedding per window.
"""
import torch.nn as nn


class xLSTMModel(nn.Module):
    def __init__(self, feat_dim=512, num_classes=512, hidden=512,
                 n_layers=4, dropout=0.3, context_length=512):
        super().__init__()
        from xlstm import (
            mLSTMBlockConfig, mLSTMLayerConfig, xLSTMBlockStack, xLSTMBlockStackConfig,
        )
        cfg = xLSTMBlockStackConfig(
            mlstm_block=mLSTMBlockConfig(
                mlstm=mLSTMLayerConfig(
                    conv1d_kernel_size=4,
                    qkv_proj_blocksize=4,
                    num_heads=4,
                )
            ),
            context_length=context_length,
            num_blocks=n_layers,
            embedding_dim=hidden,
            dropout=dropout,
            slstm_at=[],
        )
        self.input_proj = nn.Linear(feat_dim, hidden)
        self.xlstm = xLSTMBlockStack(cfg)
        self.head = nn.Linear(hidden, num_classes)

    def get_features(self, x):
        return self.xlstm(self.input_proj(x))

    def forward(self, x):
        return self.head(self.get_features(x))
