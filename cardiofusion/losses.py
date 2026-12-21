"""Entropy-regularised sparse loss for CardioFusion.

Total loss = cross-entropy
           + ``entropy_weight``  * mean predictive entropy
           + ``sparsity_weight`` * mean absolute classifier gate

* The entropy term penalises uncertain predictions, encouraging sharper
  decision boundaries (as described for the original classifier).
* The sparsity term encourages the classifier's per-class gate to stay
  small unless a class response is genuinely useful.

Weights are configurable; the defaults are starting points for this
reimplementation, not the original project's (unavailable) values.
Set either weight to 0 to disable that term.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class EntropyRegularizedSparseLoss(nn.Module):
    """Cross-entropy with entropy and gate-sparsity regularisation."""

    def __init__(
        self,
        entropy_weight: float = 0.01,
        sparsity_weight: float = 0.001,
        label_smoothing: float = 0.0,
        class_weights: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        if entropy_weight < 0 or sparsity_weight < 0:
            raise ValueError("loss weights must be non-negative")
        self.entropy_weight = entropy_weight
        self.sparsity_weight = sparsity_weight
        self.label_smoothing = label_smoothing
        self.register_buffer("class_weights", class_weights)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        gate: torch.Tensor | None = None,
    ) -> torch.Tensor:
        loss = F.cross_entropy(
            logits,
            targets,
            weight=self.class_weights,
            label_smoothing=self.label_smoothing,
        )

        if self.entropy_weight > 0:
            log_probs = F.log_softmax(logits, dim=1)
            probs = log_probs.exp()
            entropy = -(probs * log_probs).sum(dim=1).mean()
            loss = loss + self.entropy_weight * entropy

        if self.sparsity_weight > 0 and gate is not None:
            loss = loss + self.sparsity_weight * gate.abs().mean()

        return loss
