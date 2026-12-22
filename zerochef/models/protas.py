"""ProTAS temporal module (Shen and Elhamifar, CVPR 2024): a causal multi-stage TCN.

Transcribed from the authors' repository (``model.py``: ``MultiStageModel``, ``SingleStageModel``,
``DilatedResidualLayer``). The paper uses the causal action segmentation module (CAS) together
with the action progress prediction module (APP), ``use_app=True``: four stages of ten dilated
layers. Neither the task graph nor the progress loss is used, since both depend on a fixed set of
classes; the comparison is between temporal architectures, not full methods.

Open-vocabulary stages. In MS-TCN every stage after the first takes the class probabilities of the
previous one, so its input size is the number of classes and the model is tied to a vocabulary.
Here each later stage takes instead the predicted class embedding, ``softmax(logits) @ T``: the
convex combination of the class embeddings weighted by the predicted probabilities. Its size is
``d`` whatever the vocabulary. With the linear (closed-vocabulary) head the probabilities are
passed as in MS-TCN.

Causality. Dilated convolutions are padded twice on the left and the tail is cut, so window ``t``
never sees ``t + 1``.

Derived from https://github.com/Yuhan-Shen/ProTAS, which declares no licence, and through it from
MS-TCN (MIT with Commons Clause). The MIT licence of ZeroChef does not cover this file; see
THIRD_PARTY_NOTICES.md.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DilatedResidualLayer(nn.Module):
    """Dilated residual layer of MS-TCN; with ``causal`` it only looks at the past."""

    def __init__(self, dilation: int, in_channels: int, out_channels: int,
                 filter_size: int = 3, causal: bool = True, dropout: float = 0.5):
        super().__init__()
        self.causal, self.dilation = causal, dilation
        padding = int(dilation * (filter_size - 1) / 2)
        if causal:
            self.conv_dilated = nn.Conv1d(in_channels, out_channels, filter_size,
                                          padding=padding * 2, padding_mode="replicate",
                                          dilation=dilation)
        else:
            self.conv_dilated = nn.Conv1d(in_channels, out_channels, filter_size,
                                          padding=padding, dilation=dilation)
        self.conv_1x1 = nn.Conv1d(out_channels, out_channels, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = F.relu(self.conv_dilated(x))
        if self.causal:
            out = out[..., :-self.dilation * 2]        # drop the future introduced by the padding
        out = self.dropout(self.conv_1x1(out))
        return x + out


class SingleStage(nn.Module):
    """One MS-TCN stage: 1x1 input convolution, ``n_layers`` dilated layers, 1x1 output.

    With ``use_app`` the stage also has the progress branch of ProTAS (``gru_app``, ``conv_app``)
    and the 1x1 convolution that fuses the two outputs (``prob_fusion``).
    """

    def __init__(self, n_layers: int, n_f_maps: int, dim: int, num_classes: int,
                 causal: bool = True, dropout: float = 0.5, use_app: bool = False):
        super().__init__()
        self.conv_1x1 = nn.Conv1d(dim, n_f_maps, 1)
        self.layers = nn.ModuleList([
            DilatedResidualLayer(2 ** i, n_f_maps, n_f_maps, causal=causal, dropout=dropout)
            for i in range(n_layers)])
        self.conv_out = nn.Conv1d(n_f_maps, num_classes, 1)
        self.use_app = use_app
        if use_app:
            self.gru_app = nn.GRU(n_f_maps, n_f_maps, num_layers=1, batch_first=True,
                                  bidirectional=not causal)
            self.conv_app = nn.Conv1d(n_f_maps, num_classes, 1)
            self.prob_fusion = nn.Conv1d(num_classes * 2, num_classes, 1)

    def forward(self, x):
        out = self.conv_1x1(x)
        for layer in self.layers:
            out = layer(out)
        cls_out = self.conv_out(out)
        if not self.use_app:
            return cls_out
        prog, _ = self.gru_app(out.permute(0, 2, 1))
        prog = self.conv_app(prog.permute(0, 2, 1))
        return self.prob_fusion(torch.cat((cls_out, prog), dim=1))


class ProTASModel(nn.Module):
    """Causal multi-stage TCN. Input ``(B, T, feat_dim)``, output ``(B, T, num_classes)``.

    Two attributes are used by the trainer:

    * ``needs_text``: the model needs the text matrix to pass the predicted class embedding
      between stages; :meth:`set_text` is called before every forward pass.
    * ``stage_outputs``: the outputs of all stages after the last forward pass. As in MS-TCN the
      loss is applied to every stage and averaged.
    """

    needs_text = True

    def __init__(self, feat_dim: int = 512, num_classes: int = 512, hidden: int = 64,
                 n_layers: int = 10, n_stages: int = 4, dropout: float = 0.5,
                 causal: bool = True, use_app: bool = True):
        super().__init__()
        self.stage1 = SingleStage(n_layers, hidden, feat_dim, num_classes, causal, dropout, use_app)
        self.stages = nn.ModuleList([
            SingleStage(n_layers, hidden, num_classes, num_classes, causal, dropout, use_app)
            for _ in range(n_stages - 1)])
        self._text = None
        self._scale = 1.0
        self.stage_outputs: list[torch.Tensor] = []

    def set_text(self, text: torch.Tensor | None, scale: float = 1.0) -> None:
        """Text matrix ``(C, D)`` used between stages; ``None`` for the linear head."""
        self._text, self._scale = text, scale

    def _predicted_embed(self, out: torch.Tensor) -> torch.Tensor:
        """``(B, D, T)`` stage output to the predicted class embedding ``(B, D, T)``."""
        if self._text is None:
            return out.softmax(dim=1)
        e = F.normalize(out.transpose(1, 2), dim=-1)          # (B, T, D)
        t = F.normalize(self._text, dim=-1)                   # (C, D)
        probs = (self._scale * e @ t.T).softmax(-1)           # (B, T, C)
        return (probs @ t).transpose(1, 2)                    # (B, D, T)

    def get_features(self, x):
        return self.forward(x)

    def forward(self, x):
        out = self.stage1(x.transpose(1, 2))
        self.stage_outputs = [out.transpose(1, 2)]
        for s in self.stages:
            out = s(self._predicted_embed(out))
            self.stage_outputs.append(out.transpose(1, 2))
        return self.stage_outputs[-1]
