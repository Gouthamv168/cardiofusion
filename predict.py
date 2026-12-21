#!/usr/bin/env python3
"""Classify a single ECG image with a trained CardioFusion checkpoint.

Example:
    python predict.py --checkpoint checkpoints/best.pt --image path/to/ecg.png

The checkpoint must have been produced by train.py; it carries the model
configuration and class names, so no other settings are needed.

Note: this is a research/education tool, not a medical device. Do not
use its output for diagnosis or clinical decisions.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image
from torch.nn import functional as F

from cardiofusion.config import ModelConfig
from cardiofusion.data import build_transforms
from cardiofusion.model import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Path to a train.py checkpoint")
    parser.add_argument("--image", required=True, help="Path to a single ECG image")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--device", default="auto", help="'auto', 'cpu', or 'cuda'")
    return parser.parse_args()


def load_checkpoint(path: Path, device: torch.device) -> dict:
    if not path.is_file():
        raise FileNotFoundError(
            f"checkpoint not found: {path}. Train first with train.py; "
            "no pretrained weights are bundled with this repository."
        )
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except Exception:
        # Older checkpoints may need the unrestricted loader. Only ever
        # load checkpoint files from sources you trust.
        return torch.load(path, map_location=device, weights_only=False)


def main() -> None:
    args = parse_args()
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    ) if args.device == "auto" else torch.device(args.device)

    checkpoint = load_checkpoint(Path(args.checkpoint), device)
    config = ModelConfig.from_dict(checkpoint.get("model_config"))
    # Weights come from the checkpoint; never download pretrained weights here.
    config.use_pretrained_backbone = False
    class_names: list[str] = checkpoint.get(
        "class_names", [f"class_{i}" for i in range(config.num_classes)]
    )

    model = build_model(config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    image_path = Path(args.image)
    if not image_path.is_file():
        raise FileNotFoundError(f"image not found: {image_path}")
    image = Image.open(image_path).convert("RGB")
    tensor = build_transforms(config.image_size, train=False)(image)
    tensor = tensor.unsqueeze(0).to(device)

    with torch.no_grad():
        probabilities = F.softmax(model(tensor), dim=1)[0].cpu()

    top_k = min(args.top_k, len(class_names))
    scores, indices = torch.topk(probabilities, k=top_k)
    print(f"Predictions for {image_path}:")
    for score, index in zip(scores.tolist(), indices.tolist()):
        print(f"  {class_names[index]:>12s}  {score:.4f}  ({score * 100:.1f}%)")


if __name__ == "__main__":
    main()
