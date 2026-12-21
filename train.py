#!/usr/bin/env python3
"""Train CardioFusion on an ECG image-folder dataset.

Examples:
    # Dataset with class sub-folders; stratified split is automatic.
    python train.py --data-dir data/ecg_images --epochs 30

    # Dataset already split into data/train and data/val.
    python train.py --data-dir data --epochs 30 --batch-size 32

Checkpoints (best by validation macro-F1, and last) plus a JSON history
are written to --output-dir. No dataset is bundled with this repo; see
README.md ("Preparing data") for how to build one from MIT-BIH.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch

from cardiofusion.config import ModelConfig, TrainConfig
from cardiofusion.data import build_dataloaders
from cardiofusion.engine import evaluate, train_one_epoch
from cardiofusion.losses import EntropyRegularizedSparseLoss
from cardiofusion.metrics import format_metrics
from cardiofusion.model import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, help="Image-folder dataset root")
    parser.add_argument("--output-dir", default="checkpoints")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--num-classes", type=int, default=5)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--entropy-weight", type=float, default=0.01)
    parser.add_argument("--sparsity-weight", type=float, default=0.001)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Do not use ImageNet-pretrained EfficientNet weights",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="'auto' (default), 'cpu', 'cuda', or e.g. 'cuda:0'",
    )
    parser.add_argument("--resume", default=None, help="Checkpoint to resume from")
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    model_config: ModelConfig,
    class_names: list[str],
    epoch: int,
    metrics: dict,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "model_config": model_config.to_dict(),
            "class_names": class_names,
            "epoch": epoch,
            "metrics": {k: v for k, v in metrics.items() if isinstance(v, float)},
        },
        path,
    )


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)

    model_config = ModelConfig(
        num_classes=args.num_classes,
        image_size=args.image_size,
        use_pretrained_backbone=not args.no_pretrained,
    ).validate()
    train_config = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        val_fraction=args.val_fraction,
        seed=args.seed,
        num_workers=args.num_workers,
        entropy_weight=args.entropy_weight,
        sparsity_weight=args.sparsity_weight,
        label_smoothing=args.label_smoothing,
    ).validate()

    train_loader, val_loader, class_names = build_dataloaders(
        args.data_dir, model_config, train_config
    )
    print(f"Classes ({len(class_names)}): {class_names}")
    print(f"Train samples: {len(train_loader.dataset)} | Val samples: {len(val_loader.dataset)}")

    model = build_model(model_config).to(device)
    print(f"CNN backbone: {model.backbone_name} | Device: {device}")
    if model.backbone_name == "fallback_cnn":
        print(
            "WARNING: EfficientNet/torchvision weights unavailable, using the "
            "lightweight fallback CNN. Results will not be comparable to the "
            "EfficientNet configuration."
        )

    start_epoch = 1
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state"])
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        print(f"Resumed from {args.resume} at epoch {start_epoch}")

    criterion = EntropyRegularizedSparseLoss(
        entropy_weight=train_config.entropy_weight,
        sparsity_weight=train_config.sparsity_weight,
        label_smoothing=train_config.label_smoothing,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_config.learning_rate,
        weight_decay=train_config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(train_config.epochs, 1)
    )

    output_dir = Path(args.output_dir)
    history: list[dict] = []
    best_f1 = -1.0

    for epoch in range(start_epoch, train_config.epochs + 1):
        train_stats = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            grad_clip=train_config.grad_clip,
        )
        val_metrics = evaluate(
            model, val_loader, criterion, device, model_config.num_classes
        )
        scheduler.step()

        print(
            f"Epoch {epoch:03d}/{train_config.epochs} "
            f"train_loss={train_stats['loss']:.4f} "
            f"train_acc={train_stats['accuracy']:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} {format_metrics(val_metrics)}"
        )
        history.append(
            {
                "epoch": epoch,
                "train": train_stats,
                "val": {k: v for k, v in val_metrics.items() if isinstance(v, float)},
            }
        )

        save_checkpoint(
            output_dir / "last.pt", model, model_config, class_names, epoch, val_metrics
        )
        if float(val_metrics["f1_macro"]) > best_f1:
            best_f1 = float(val_metrics["f1_macro"])
            save_checkpoint(
                output_dir / "best.pt", model, model_config, class_names, epoch, val_metrics
            )
            print(f"  New best val macro-F1: {best_f1:.4f} (saved best.pt)")

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Done. Best val macro-F1: {best_f1:.4f}. Checkpoints in {output_dir}/")


if __name__ == "__main__":
    main()
