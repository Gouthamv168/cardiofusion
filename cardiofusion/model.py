"""CardioFusion: dual-stream ECG image classification model.

Architecture (fresh reimplementation of the published description):

1. **CNN stream** -- EfficientNet-B0 backbone (torchvision) producing a
   feature map, refined by a CBAM attention block and pooled to a vector.
   If torchvision or its pretrained weights are unavailable, a small
   built-in CNN is used instead so the code still runs; the fallback is
   reported via :attr:`CardioFusion.backbone_name`.
2. **ViT stream** -- a small Vision Transformer encoder over image
   patches, contributing global context.
3. **Fusion + classifier** -- the two branch vectors are projected,
   concatenated, fused through a Parametric-Mish MLP, and classified by
   a sparse adaptive head (learnable per-class gate and temperature).
   Training adds an entropy-regularisation and sparsity penalty; see
   :mod:`cardiofusion.losses`.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .activations import AELU, ParametricMish
from .attention import CBAM
from .config import ModelConfig
from .vit import ViTEncoder


class _FallbackCNN(nn.Module):
    """Small CNN used when torchvision/EfficientNet is unavailable.

    This keeps the repository runnable in minimal environments. It is
    not a substitute for the EfficientNet backbone when comparing
    results with the original project.
    """

    out_channels = 256

    def __init__(self, in_channels: int = 3) -> None:
        super().__init__()

        def block(cin: int, cout: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(cin, cout, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(
            block(in_channels, 64),
            block(64, 128),
            block(128, self.out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x)


class _EfficientNetFeatures(nn.Module):
    """EfficientNet-B0 feature extractor (classification head removed)."""

    out_channels = 1280

    def __init__(self, pretrained: bool) -> None:
        super().__init__()
        from torchvision import models  # imported lazily; may be absent

        weights = None
        if pretrained:
            weights = models.EfficientNet_B0_Weights.DEFAULT
        backbone = models.efficientnet_b0(weights=weights)
        self.features = backbone.features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x)


class SparseAdaptiveClassifier(nn.Module):
    """Linear classifier with a learnable gate and temperature.

    ``logits = (W h + b) * sigmoid(gate) / temperature``

    The gate lets the model suppress unhelpful class responses; the
    sparsity penalty in the loss encourages most gate values to stay
    small, which is the "sparse adaptive" behaviour described for the
    original classifier. The temperature is kept positive.
    """

    def __init__(self, in_features: int, num_classes: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, num_classes)
        self.gate = nn.Parameter(torch.zeros(num_classes))
        # softplus(0.5413) ~= 1.0 -> starts as an ordinary classifier.
        self.temperature_raw = nn.Parameter(torch.tensor(0.5413))

    @property
    def temperature(self) -> torch.Tensor:
        return F.softplus(self.temperature_raw)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gate = torch.sigmoid(self.gate)
        logits = self.linear(x) * gate / self.temperature
        return logits, gate


class CardioFusion(nn.Module):
    """Dual-stream (CNN + CBAM, ViT) ECG image classifier."""

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = (config or ModelConfig()).validate()

        # --- CNN stream -------------------------------------------------
        self.backbone_name = "efficientnet_b0"
        try:
            self.backbone: nn.Module = _EfficientNetFeatures(
                pretrained=self.config.use_pretrained_backbone
            )
            cnn_channels = _EfficientNetFeatures.out_channels
        except Exception:
            # torchvision missing, or pretrained weights could not be
            # downloaded. Fall back rather than failing outright; the
            # caller can inspect ``backbone_name`` to see what ran.
            self.backbone = _FallbackCNN(in_channels=self.config.in_channels)
            cnn_channels = _FallbackCNN.out_channels
            self.backbone_name = "fallback_cnn"

        self.cbam = CBAM(cnn_channels, reduction=self.config.cbam_reduction)
        self.cnn_projection = nn.Sequential(
            nn.Linear(cnn_channels, self.config.branch_dim),
            AELU(),
            nn.Dropout(self.config.dropout),
        )

        # --- ViT stream -------------------------------------------------
        self.vit = ViTEncoder(self.config)
        self.vit_projection = nn.Sequential(
            nn.Linear(self.config.vit_dim, self.config.branch_dim),
            ParametricMish(),
            nn.Dropout(self.config.dropout),
        )

        # --- Fusion + classifier ---------------------------------------
        self.fusion = nn.Sequential(
            nn.Linear(self.config.branch_dim * 2, self.config.fusion_dim),
            ParametricMish(),
            nn.Dropout(self.config.dropout),
        )
        self.classifier = SparseAdaptiveClassifier(
            self.config.fusion_dim, self.config.num_classes
        )

    def forward(
        self, x: torch.Tensor, return_aux: bool = False
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        """Classify a batch of ECG images.

        Args:
            x: Image tensor of shape ``(B, C, image_size, image_size)``.
            return_aux: If true, also return the classifier ``gate`` and
                fused ``features`` (used by the regularised loss).

        Returns:
            Logits of shape ``(B, num_classes)``, or a dict with
            ``logits``/``gate``/``features`` when ``return_aux`` is set.
        """
        cnn_map = self.cbam(self.backbone(x))
        cnn_vector = torch.flatten(F.adaptive_avg_pool2d(cnn_map, 1), 1)
        cnn_branch = self.cnn_projection(cnn_vector)

        vit_branch = self.vit_projection(self.vit(x))

        fused = self.fusion(torch.cat([cnn_branch, vit_branch], dim=1))
        logits, gate = self.classifier(fused)

        if return_aux:
            return {"logits": logits, "gate": gate, "features": fused}
        return logits


def build_model(config: ModelConfig | None = None) -> CardioFusion:
    """Convenience constructor used by the training/inference scripts."""
    return CardioFusion(config)
