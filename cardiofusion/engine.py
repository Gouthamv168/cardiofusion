"""Training and evaluation loops."""

from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import DataLoader

from .losses import EntropyRegularizedSparseLoss
from .metrics import classification_metrics


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: EntropyRegularizedSparseLoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: float = 1.0,
) -> dict[str, float]:
    """Run one training epoch; return mean loss and training accuracy."""
    model.train()
    total_loss = 0.0
    correct = 0
    seen = 0

    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        optimizer.zero_grad(set_to_none=True)

        output = model(images, return_aux=True)
        loss = criterion(output["logits"], targets, gate=output["gate"])
        loss.backward()
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        batch = targets.size(0)
        total_loss += loss.item() * batch
        correct += (output["logits"].argmax(dim=1) == targets).sum().item()
        seen += batch

    return {"loss": total_loss / max(seen, 1), "accuracy": correct / max(seen, 1)}


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: EntropyRegularizedSparseLoss,
    device: torch.device,
    num_classes: int,
) -> dict[str, float | list[dict[str, float]]]:
    """Evaluate on a loader; return loss plus classification metrics."""
    model.eval()
    total_loss = 0.0
    seen = 0
    y_true: list[int] = []
    y_pred: list[int] = []

    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        output = model(images, return_aux=True)
        loss = criterion(output["logits"], targets, gate=output["gate"])

        batch = targets.size(0)
        total_loss += loss.item() * batch
        seen += batch
        y_true.extend(targets.cpu().tolist())
        y_pred.extend(output["logits"].argmax(dim=1).cpu().tolist())

    metrics = classification_metrics(y_true, y_pred, num_classes)
    metrics["loss"] = total_loss / max(seen, 1)
    return metrics
