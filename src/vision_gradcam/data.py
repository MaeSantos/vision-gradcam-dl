"""Fashion-MNIST dataloaders, augmentation, and image preprocessing utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from vision_gradcam.config import IMAGE_SIZE, NORM_MEAN, NORM_STD


@dataclass(frozen=True)
class DataBundle:
    """Train, validation, and test DataLoaders plus raw test dataset reference."""

    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    test_dataset: datasets.FashionMNIST | Subset


def build_train_transform() -> transforms.Compose:
    """Training transforms with mild geometric augmentation and RandomErasing."""
    return transforms.Compose(
        [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomAffine(degrees=8, translate=(0.08, 0.08)),
            transforms.ToTensor(),
            transforms.Normalize((NORM_MEAN,), (NORM_STD,)),
            transforms.RandomErasing(p=0.20, scale=(0.02, 0.12)),
        ]
    )


def build_eval_transform() -> transforms.Compose:
    """Deterministic evaluation transforms."""
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((NORM_MEAN,), (NORM_STD,)),
        ]
    )


def load_fashion_mnist(
    data_dir: Path,
    batch_size: int = 128,
    val_fraction: float = 0.10,
    seed: int = 42,
    num_workers: int = 0,
    max_train_samples: int | None = None,
    max_test_samples: int | None = None,
) -> DataBundle:
    """Download/load Fashion-MNIST and construct stratified train/val/test loaders."""
    data_dir.mkdir(parents=True, exist_ok=True)

    full_train_aug = datasets.FashionMNIST(
        root=str(data_dir), train=True, download=True, transform=build_train_transform()
    )
    full_train_eval = datasets.FashionMNIST(
        root=str(data_dir), train=True, download=False, transform=build_eval_transform()
    )
    test_ds: datasets.FashionMNIST | Subset = datasets.FashionMNIST(
        root=str(data_dir), train=False, download=True, transform=build_eval_transform()
    )

    targets = np.asarray(full_train_aug.targets, dtype=int)
    indices = np.arange(len(targets))

    if max_train_samples is not None and max_train_samples < len(indices):
        rng = np.random.default_rng(seed)
        chosen: list[np.ndarray] = []
        per_class = max(2, max_train_samples // 10)
        for c in range(10):
            c_idx = indices[targets == c]
            chosen.append(rng.choice(c_idx, size=min(per_class, len(c_idx)), replace=False))
        indices = np.concatenate(chosen)
        targets = targets[indices]

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
    tr_rel, va_rel = next(splitter.split(indices, targets))
    train_idx = indices[tr_rel].tolist()
    val_idx = indices[va_rel].tolist()

    if max_test_samples is not None and max_test_samples < len(test_ds):
        test_ds = Subset(test_ds, list(range(max_test_samples)))

    train_loader = DataLoader(
        Subset(full_train_aug, train_idx),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        Subset(full_train_eval, val_idx),
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=num_workers,
    )
    return DataBundle(
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        test_dataset=test_ds,
    )


def preprocess_pil_image(
    image: Image.Image,
    auto_invert_light_bg: bool = True,
) -> tuple[torch.Tensor, np.ndarray]:
    """Convert any PIL image into a normalized (1, 1, 28, 28) tensor and [0, 1] 28x28 display array."""
    gray = ImageOps.grayscale(image)
    resized = gray.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0

    # Fashion-MNIST items are light foreground on a dark background; invert white-background photos.
    if auto_invert_light_bg:
        border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
        if float(border.mean()) > 0.65:
            arr = 1.0 - arr

    normalized = (arr - NORM_MEAN) / NORM_STD
    tensor = torch.from_numpy(normalized).unsqueeze(0).unsqueeze(0)
    return tensor, arr
