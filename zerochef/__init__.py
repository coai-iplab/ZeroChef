"""ZeroChef: online open-vocabulary key-step segmentation in egocentric procedural videos.

``import zerochef as zc`` gives one function per experiment of the paper, and :mod:`zerochef.paper`
builds its tables and figure from their results::

    import zerochef as zc

    zc.configure(root="/data/zerochef")      # annotations/, features/, text/, runs/
    zc.check_data()

    r = zc.specialist("egtea", model="miniroad", head="text", seed=0)
    g = zc.generalist(model="miniroad", seed=0)
    z = zc.lodo("pc_assembly", model="miniroad", seed=0)
    print(zc.paper.table2())

See the documentation for data preparation (:mod:`zerochef.features`).
"""
from . import data, evaluation, features, inference, models, paper, prompts, training
from .experiments import (Job, Paths, check_data, configure, cosine_match, cosine_match_job,
                          finetune, finetune_job, generalist, generalist_job, lodo,
                          lodo_checkpoint, lodo_job, paths, specialist, specialist_job, subsets)
from .results import Result
from .training.config import (InferenceConfig, LossConfig, ModelConfig, TrainConfig,
                              TrainingConfig, WindowConfig)
from .training.trainer import train_all

__version__ = "1.0.0"

__all__ = [
    "configure", "paths", "Paths", "check_data", "subsets",
    "specialist", "generalist", "lodo", "finetune", "cosine_match", "lodo_checkpoint",
    "specialist_job", "generalist_job", "lodo_job", "finetune_job", "cosine_match_job", "Job",
    "Result", "train_all", "TrainConfig", "ModelConfig", "WindowConfig", "TrainingConfig",
    "LossConfig", "InferenceConfig",
    "data", "evaluation", "features", "inference", "models", "paper", "prompts", "training",
]
