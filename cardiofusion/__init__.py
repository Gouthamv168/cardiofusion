"""CardioFusion: dual-stream ECG image classification.

Fresh reimplementation of the architecture described in the original
CardioFusion project (EfficientNet + CBAM, Vision Transformer stream,
entropy-regularised sparse adaptive classifier). See README.md for an
honest account of what this code is and is not.

``ModelConfig``/``TrainConfig`` are importable without PyTorch;
``CardioFusion``/``build_model`` are loaded lazily on first access.
"""

from typing import Any

from .config import ModelConfig, TrainConfig

__all__ = ["CardioFusion", "ModelConfig", "TrainConfig", "build_model"]
__version__ = "0.1.0"


def __getattr__(name: str) -> Any:
    if name in ("CardioFusion", "build_model"):
        from . import model

        return getattr(model, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
