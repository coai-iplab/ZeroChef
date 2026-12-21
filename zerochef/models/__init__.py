"""Causal temporal modules.

All four map a sequence of frame features ``(B, T, feat_dim)`` to a sequence ``(B, T, n_out)``,
where ``n_out`` is the embedding size ``d`` with the text head and the number of classes with the
closed-vocabulary linear head.

The ``xlstm`` and ``mamba-ssm`` packages are imported only when the corresponding module is built,
so the rest of the package works without them.
"""
from __future__ import annotations

from .mamba import MambaModel
from .miniroad import MiniROADModel
from .protas import ProTASModel
from .xlstm import xLSTMModel

#: Model classes by name.
MODELS = {"xlstm": xLSTMModel, "mamba": MambaModel, "miniroad": MiniROADModel,
          "protas": ProTASModel}

#: Names used in the paper.
MODEL_NAMES = {"xlstm": "xLSTM", "mamba": "Mamba", "miniroad": "MiniROAD", "protas": "ProTAS"}

#: Configuration of each module in the paper (Sec. 4.2). ProTAS is CAS + APP (``protas_app``).
PAPER_CONFIGS: dict[str, dict] = {
    "xlstm": dict(hidden=512, n_layers=4, dropout=0.3),
    "mamba": dict(hidden=512, n_layers=4, dropout=0.3),
    "miniroad": dict(hidden=512, n_layers=1, dropout=0.2),
    "protas": dict(hidden=64, n_layers=10, dropout=0.5, n_stages=4, protas_app=True),
}

#: Widths of the parameter budgets of Table 3 (S ~ 0.9M, M ~ 3.2M, L ~ 7.0M parameters); only the
#: width changes. ProTAS has no S budget: its fusion layers alone exceed 2M parameters.
CAPACITY_WIDTHS: dict[str, dict[str, int]] = {
    "xlstm": {"S": 160, "M": 336, "L": 512},
    "mamba": {"S": 160, "M": 320, "L": 512},
    "miniroad": {"S": 240, "M": 512, "L": 800},
    "protas": {"M": 64, "L": 144},
}


def build_model(model_type: str, feat_dim: int, n_out: int, hidden: int, n_layers: int,
                dropout: float, seq_len: int = 512, d_state: int = 16, d_conv: int = 4,
                expand: int = 2, n_stages: int = 4, protas_app: bool = True):
    """Build a temporal module. Arguments that do not apply to ``model_type`` are ignored."""
    kw = dict(feat_dim=feat_dim, num_classes=n_out, hidden=hidden, n_layers=n_layers,
              dropout=dropout)
    if model_type == "xlstm":
        kw["context_length"] = seq_len
    elif model_type == "mamba":
        kw.update(d_state=d_state, d_conv=d_conv, expand=expand)
    elif model_type == "protas":
        kw.update(n_stages=n_stages, causal=True, use_app=protas_app)
    elif model_type not in MODELS:
        raise KeyError(f"unknown model {model_type!r}; expected one of {list(MODELS)}")
    return MODELS[model_type](**kw)


def count_parameters(model) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


__all__ = ["MODELS", "MODEL_NAMES", "PAPER_CONFIGS", "CAPACITY_WIDTHS", "build_model",
           "count_parameters", "xLSTMModel", "MambaModel", "MiniROADModel", "ProTASModel"]
