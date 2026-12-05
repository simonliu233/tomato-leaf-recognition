"""Experiment settings. Paths may also be overridden on the command line."""

from dataclasses import dataclass
from pathlib import Path

from project_paths import PLANTVILLAGE_ROOT


DATA_ROOT = PLANTVILLAGE_ROOT


@dataclass(frozen=True)
class Hyperparameters:
    lr: float = 1e-3
    batch_size: int = 32
    dropout: float = 0.3
    weight_decay: float = 1e-4


# One-factor changes against the first trial: LR, batch size, and dropout.
TRIALS = (
    Hyperparameters(),
    Hyperparameters(lr=3e-4),
    Hyperparameters(batch_size=64),
    Hyperparameters(dropout=0.5),
)


@dataclass(frozen=True)
class Settings:
    color: Path = DATA_ROOT / "color"
    grayscale: Path = DATA_ROOT / "grayscale"
    leaf_map: Path = DATA_ROOT / "leaf-map.json"
    seeds: tuple = (42, 100, 999)
    split_seed: int = 42
    image_size: int = 224
    epochs: int = 25
    tune_epochs: int = 4
    warmup_epochs: int = 2
    patience: int = 6
    workers: int = 4
    class_balance: bool = False
    amp: bool = True
    segmented: Path = DATA_ROOT / "segmented"
    preprocessing: str = "resize"
    training_crop: bool = False
    segmented_probability: float = 0.0
    fine_tune_layers: int = 1
    backbone_lr_factor: float = 0.1
    eval_workers: int = 0


# Fixed before testing; these are intentional stress tests, not random test augmentation.
CONDITIONS = (
    ("clean", 0.0),
    ("brightness", 0.6), ("brightness", 0.8),
    ("brightness", 1.2), ("brightness", 1.4),
    ("blur", 1.0), ("blur", 2.0), ("blur", 3.0),
    ("jpeg", 80), ("jpeg", 50), ("jpeg", 30),
)
