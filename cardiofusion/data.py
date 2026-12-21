"""Dataset loading for ECG images organised in class folders.

Expected layouts (either is accepted)::

    data/                      data/
      class_a/*.png              train/class_a/*.png
      class_b/*.png              train/class_b/*.png
      ...                        val/class_a/*.png
                                 val/class_b/*.png

With the first layout, a stratified train/validation split is made
automatically. Class names come from folder names and are stored in
the training checkpoint, so inference always uses the same label order.

Important: if your images are beats cut from longer recordings, split
by *patient/record* before creating these folders. Random beat-level
splits leak near-duplicate beats from the same patient into both sets
and inflate validation scores.
"""

from __future__ import annotations

import random
from pathlib import Path

from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from .config import IMAGENET_MEAN, IMAGENET_STD, ModelConfig, TrainConfig


def build_transforms(image_size: int, train: bool) -> transforms.Compose:
    """Image preprocessing; augmentation only for the training split.

    Augmentation is deliberately conservative for ECG traces: small
    rotations/shifts/scale and brightness/contrast changes. Horizontal
    flipping is *not* used because it reverses the time axis of the
    waveform and can change the meaning of a beat.
    """
    steps: list[object] = [transforms.Resize((image_size, image_size))]
    if train:
        steps += [
            transforms.RandomAffine(
                degrees=5, translate=(0.03, 0.03), scale=(0.95, 1.05)
            ),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
        ]
    steps += [
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]
    return transforms.Compose(steps)


def stratified_split_indices(
    targets: list[int], val_fraction: float, seed: int
) -> tuple[list[int], list[int]]:
    """Split indices so each class keeps roughly ``val_fraction`` in val."""
    rng = random.Random(seed)
    by_class: dict[int, list[int]] = {}
    for index, label in enumerate(targets):
        by_class.setdefault(label, []).append(index)

    train_indices: list[int] = []
    val_indices: list[int] = []
    for indices in by_class.values():
        shuffled = indices[:]
        rng.shuffle(shuffled)
        n_val = int(round(len(shuffled) * val_fraction))
        # Keep at least one sample of each class in both splits when possible.
        if len(shuffled) >= 2:
            n_val = min(max(n_val, 1), len(shuffled) - 1)
        val_indices.extend(shuffled[:n_val])
        train_indices.extend(shuffled[n_val:])

    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    return train_indices, val_indices


def _image_folder(path: Path, image_size: int, train: bool) -> datasets.ImageFolder:
    if not path.is_dir():
        raise FileNotFoundError(f"dataset directory not found: {path}")
    dataset = datasets.ImageFolder(
        root=str(path), transform=build_transforms(image_size, train=train)
    )
    if len(dataset) == 0:
        raise ValueError(f"no images found under {path}")
    return dataset


def build_dataloaders(
    data_dir: str | Path,
    model_config: ModelConfig,
    train_config: TrainConfig,
) -> tuple[DataLoader, DataLoader, list[str]]:
    """Return ``(train_loader, val_loader, class_names)``."""
    root = Path(data_dir)
    image_size = model_config.image_size

    if (root / "train").is_dir() and (root / "val").is_dir():
        train_dataset: Dataset = _image_folder(root / "train", image_size, train=True)
        val_dataset: Dataset = _image_folder(root / "val", image_size, train=False)
        class_names = train_dataset.classes  # type: ignore[attr-defined]
        if val_dataset.classes != class_names:  # type: ignore[attr-defined]
            raise ValueError(
                "train/ and val/ must contain the same class folders; "
                f"got train={class_names}, val={val_dataset.classes}"  # type: ignore[attr-defined]
            )
    else:
        full_train = _image_folder(root, image_size, train=True)
        full_val = _image_folder(root, image_size, train=False)
        class_names = full_train.classes
        train_idx, val_idx = stratified_split_indices(
            list(full_train.targets), train_config.val_fraction, train_config.seed
        )
        train_dataset = Subset(full_train, train_idx)
        val_dataset = Subset(full_val, val_idx)

    if len(class_names) != model_config.num_classes:
        raise ValueError(
            f"dataset has {len(class_names)} classes {class_names}, but the model "
            f"is configured for num_classes={model_config.num_classes}. "
            "Pass --num-classes to match your dataset."
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=train_config.batch_size,
        shuffle=True,
        num_workers=train_config.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=train_config.batch_size,
        shuffle=False,
        num_workers=train_config.num_workers,
        pin_memory=True,
    )
    return train_loader, val_loader, class_names
