"""Training engine: featurizer, logistic regression with AdamW, schedules, checkpoints, loop, sweeps."""
from .loop import train, TrainResult, SimulatedCrash, TrainingPaused, BudgetExceeded
from .checkpoint import CheckpointStore, CheckpointError
from .optim import lr_at, lr_finder, SpikeDetector
from .model import LogReg, featurize

__all__ = [
    "train", "TrainResult", "SimulatedCrash", "TrainingPaused", "BudgetExceeded",
    "CheckpointStore", "CheckpointError", "lr_at", "lr_finder", "SpikeDetector", "LogReg", "featurize",
]
