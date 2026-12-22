"""Configuration, dataset statistics, class labels, and project paths."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
SAMPLES_DIR = PROJECT_ROOT / "assets" / "samples"

FASHION_MNIST_CLASSES: tuple[str, ...] = (
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
)

IMAGE_SIZE = 28
NORM_MEAN = 0.2860
NORM_STD = 0.3530


@dataclass(frozen=True)
class TrainConfig:
    """Hyperparameters and output paths for reproducible training."""

    epochs: int = 10
    batch_size: int = 128
    learning_rate: float = 2e-3
    weight_decay: float = 1e-4
    label_smoothing: float = 0.05
    val_fraction: float = 0.10
    max_train_samples: int | None = None
    max_test_samples: int | None = None
    seed: int = 42
    num_workers: int = 0
    data_dir: Path = DATA_DIR
    artifact_dir: Path = ARTIFACTS_DIR
    reports_dir: Path = REPORTS_DIR
    figures_dir: Path = FIGURES_DIR
    samples_dir: Path = SAMPLES_DIR
