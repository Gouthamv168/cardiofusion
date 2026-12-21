"""Custom activation functions described for CardioFusion.

The original project reported using a Parametric Mish and an AELU
(adaptive ELU) activation to improve gradient stability. The exact
original parameterisations were not available, so the implementations
below are clean, documented interpretations of those ideas:

* :class:`ParametricMish` -- Mish with a learnable positive slope inside
  the softplus term.
* :class:`AELU` -- ELU with a learnable positive ``alpha`` for the
  negative branch.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class ParametricMish(nn.Module):
    """Mish activation with a learnable slope.

    ``f(x) = x * tanh(softplus(beta * x))`` where ``beta`` is learned
    and constrained to stay positive via a softplus reparameterisation.
    With the default initialisation ``beta`` starts at approximately 1,
    which recovers the standard Mish activation.
    """

    def __init__(self) -> None:
        super().__init__()
        # softplus(0.5413) ~= 1.0, so training starts from plain Mish.
        self.beta_raw = nn.Parameter(torch.tensor(0.5413))

    @property
    def beta(self) -> torch.Tensor:
        return F.softplus(self.beta_raw)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.tanh(F.softplus(self.beta * x))

    def extra_repr(self) -> str:
        return f"beta={float(self.beta.detach()):.4f}"


class AELU(nn.Module):
    """Adaptive ELU: ELU with a learnable negative-branch scale.

    ``f(x) = x`` for ``x > 0`` and ``alpha * (exp(x) - 1)`` otherwise,
    where ``alpha`` is learned and kept positive. The default
    initialisation gives ``alpha ~= 1``, i.e. standard ELU.
    """

    def __init__(self) -> None:
        super().__init__()
        self.alpha_raw = nn.Parameter(torch.tensor(0.5413))

    @property
    def alpha(self) -> torch.Tensor:
        return F.softplus(self.alpha_raw)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha = self.alpha
        return torch.where(x > 0, x, alpha * (torch.exp(x.clamp(max=0.0)) - 1.0))

    def extra_repr(self) -> str:
        return f"alpha={float(self.alpha.detach()):.4f}"
