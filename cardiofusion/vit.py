"""A small Vision Transformer encoder stream.

Kept intentionally compact: ECG image datasets derived from MIT-BIH are
usually modest in size, so a large ViT would overfit quickly. The CNN
stream carries most of the representational load; this stream adds
global context over image patches.
"""

from __future__ import annotations

import torch
from torch import nn

from .config import ModelConfig


class PatchEmbedding(nn.Module):
    """Split an image into non-overlapping patches and embed each one."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.patch_size = config.patch_size
        self.num_patches = config.num_patches
        self.projection = nn.Conv2d(
            config.in_channels,
            config.vit_dim,
            kernel_size=config.patch_size,
            stride=config.patch_size,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, C, H, W) -> (B, vit_dim, grid, grid) -> (B, num_patches, vit_dim)
        x = self.projection(x)
        return x.flatten(2).transpose(1, 2)


class ViTEncoder(nn.Module):
    """Patch embedding + class token + Transformer encoder."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.patch_embedding = PatchEmbedding(config)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, config.vit_dim))
        self.position_embedding = nn.Parameter(
            torch.zeros(1, config.num_patches + 1, config.vit_dim)
        )
        self.dropout = nn.Dropout(config.dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.vit_dim,
            nhead=config.vit_heads,
            dim_feedforward=int(config.vit_dim * config.vit_mlp_ratio),
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=config.vit_depth)
        self.norm = nn.LayerNorm(config.vit_dim)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.position_embedding, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the class-token representation, shape ``(B, vit_dim)``."""
        patches = self.patch_embedding(x)
        cls = self.cls_token.expand(x.size(0), -1, -1)
        tokens = torch.cat([cls, patches], dim=1)
        tokens = self.dropout(tokens + self.position_embedding)
        encoded = self.encoder(tokens)
        return self.norm(encoded[:, 0])
