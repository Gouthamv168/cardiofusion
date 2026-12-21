"""Configuration for the CardioFusion reimplementation.

This module deliberately has no PyTorch dependency so that configuration
validation can be unit-tested in a lightweight environment.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class ModelConfig:
    """Hyperparameters for the dual-stream CardioFusion model.

    The defaults are sensible starting points for this reimplementation.
    They are *not* claimed to be the original project's hyperparameters,
    which were not available when this code was written.
    """

    num_classes: int = 5
    image_size: int = 224
    in_channels: int = 3

    # CNN stream
    use_pretrained_backbone: bool = True
    cbam_reduction: int = 16

    # Vision Transformer stream
    patch_size: int = 32
    vit_dim: int = 192
    vit_depth: int = 3
    vit_heads: int = 6
    vit_mlp_ratio: float = 2.0

    # Fusion / classifier
    branch_dim: int = 256
    fusion_dim: int = 256
    dropout: float = 0.3

    def validate(self) -> "ModelConfig":
        """Raise ``ValueError`` if the configuration is inconsistent."""
        if self.num_classes < 2:
            raise ValueError("num_classes must be at least 2")
        if self.image_size <= 0 or self.patch_size <= 0:
            raise ValueError("image_size and patch_size must be positive")
        if self.image_size % self.patch_size != 0:
            raise ValueError(
                "image_size must be divisible by patch_size "
                f"(got image_size={self.image_size}, patch_size={self.patch_size})"
            )
        if self.vit_dim % self.vit_heads != 0:
            raise ValueError("vit_dim must be divisible by vit_heads")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.cbam_reduction < 1:
            raise ValueError("cbam_reduction must be at least 1")
        return self

    @property
    def num_patches(self) -> int:
        """Number of image patches fed to the ViT stream."""
        side = self.image_size // self.patch_size
        return side * side

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, Any] | None) -> "ModelConfig":
        """Build a config from a (possibly partial) dictionary.

        Unknown keys are ignored so older/newer checkpoints remain loadable.
        """
        if not values:
            return cls().validate()
        known = {name for name in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        filtered = {k: v for k, v in values.items() if k in known}
        return cls(**filtered).validate()


@dataclass
class TrainConfig:
    """Training hyperparameters (defaults for this reimplementation)."""

    epochs: int = 30
    batch_size: int = 32
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    val_fraction: float = 0.2
    seed: int = 42
    num_workers: int = 2
    entropy_weight: float = 0.01
    sparsity_weight: float = 0.001
    grad_clip: float = 1.0
    label_smoothing: float = 0.0

    def validate(self) -> "TrainConfig":
        if self.epochs < 1:
            raise ValueError("epochs must be at least 1")
        if self.batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        if not 0.0 < self.val_fraction < 1.0:
            raise ValueError("val_fraction must be in (0, 1)")
        if self.entropy_weight < 0 or self.sparsity_weight < 0:
            raise ValueError("loss weights must be non-negative")
        return self

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ImageNet statistics, used because the CNN backbone is normally
# initialised with ImageNet-pretrained EfficientNet weights.
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

# NOTE: class names are read from the dataset folder names at training
# time and stored in the checkpoint. The original project's exact five
# class labels were not available for this reimplementation, so no label
# names are hard-coded here. If you use the common AAMI grouping of
# MIT-BIH beats, your folders might be named e.g. N, S, V, F, Q -- but
# confirm the label scheme against your own data preparation.
