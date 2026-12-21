"""Configuration of one training run (three folds of one model on one dataset).

The defaults are those of the paper: causal labelling at the end of each window, plain
cross-entropy, fixed temperature, and the causal mode filter for model selection.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

from ..models import PAPER_CONFIGS


@dataclass
class ModelConfig:
    type: str = "miniroad"         #: xlstm | mamba | miniroad | protas
    head: str = "text"             #: text (open vocabulary) | linear (closed vocabulary)
    hidden: int = 512
    n_layers: int = 1
    dropout: float = 0.2
    n_stages: int = 4              #: ProTAS only
    protas_app: bool = True        #: ProTAS only: keep the progress (APP) branch
    d_state: int = 16              #: Mamba only
    d_conv: int = 4                #: Mamba only
    expand: int = 2                #: Mamba only

    @classmethod
    def paper(cls, model_type: str, head: str = "text", **overrides) -> "ModelConfig":
        """The configuration of ``model_type`` used in the paper, with optional overrides."""
        if model_type not in PAPER_CONFIGS:
            raise KeyError(f"unknown model {model_type!r}; expected one of {list(PAPER_CONFIGS)}")
        return cls(type=model_type, head=head, **{**PAPER_CONFIGS[model_type], **overrides})


@dataclass
class WindowConfig:
    num_frames: int = 4            #: frames per EgoVideo clip (a constant of the checkpoint)
    frame_sample: int = 16         #: video frames between two consecutive features
    stride: int = 1                #: features between two consecutive windows
    label_at: str = "end"          #: end (causal) | center: the instant a window is labelled at


@dataclass
class TrainingConfig:
    seq_len: int = 512             #: consecutive windows per training crop
    crops_per_video: int = 8       #: crops per training video and epoch
    val_fraction: float = 0.2      #: share of the training videos held out for early stopping
    epochs: int = 100
    patience: int = 20             #: epochs without a better validation edit before stopping
    batch_size: int = 16
    lr: float = 4e-4
    weight_decay: float = 5e-3
    seed: int = 0
    num_workers: int = 2           #: DataLoader workers


@dataclass
class LossConfig:
    smooth_lambda: float = 0.0     #: weight of a temporal smoothness (TMSE) term; 0 in the paper
    bg_weight: float = 1.0         #: weight of the background class in the cross-entropy
    logit_scale: float | None = None   #: None = the value stored with the text embeddings
    learn_scale: bool = False      #: learn the temperature (initialised from the value above)


@dataclass
class InferenceConfig:
    filter: str = "mode_causal"    #: filter for model selection on validation and the main result
    kernel: int = 5                #: windows seen by the filter
    #: filters evaluated on the test videos, all from the same probabilities
    eval_filters: tuple[str, ...] = ("none", "mode_causal")


@dataclass
class TrainConfig:
    """One run: three folds of one temporal module on one subset, or on the union of the six."""

    ann_root: str = "data/annotations"   #: annotation root (see :mod:`zerochef.data.egoprocel`)
    features_dir: str = "data/features"  #: one ``<video>.npy`` per video
    text_embeds: str = "data/text/egtea.npz"   #: vocabulary of ``dataset``
    dataset: str = "egtea"         #: a subset key, or ``union``
    holdout: str | None = None     #: with ``union``: a subset excluded from training (LODO)
    eval_restricted: bool = False  #: with ``union``: also test on each subset's own vocabulary
    train_fraction: float | None = None   #: keep this fraction of the training videos
    fraction_subset: str | None = None    #: with ``union``: the subset the fraction applies to
    init_from: str | None = None   #: checkpoint to start every fold from (fine-tuning)
    #: name -> vocabulary file with the same classes, evaluated on the test videos (rephrasings)
    text_variants: dict[str, str] = field(default_factory=dict)
    #: vocabulary files with alternative phrasings, drawn at random during training
    train_text_variants: list[str] = field(default_factory=list)
    save_checkpoint: str | None = None    #: where to save the model of the best fold
    model: ModelConfig = field(default_factory=ModelConfig)
    window: WindowConfig = field(default_factory=WindowConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "TrainConfig":
        d = dict(d)
        sections = {"model": ModelConfig, "window": WindowConfig, "training": TrainingConfig,
                    "loss": LossConfig, "inference": InferenceConfig}
        for key, kind in sections.items():
            if key in d:
                d[key] = kind(**d[key])
        if "inference" in d:
            d["inference"].eval_filters = tuple(d["inference"].eval_filters)
        return cls(**d)
