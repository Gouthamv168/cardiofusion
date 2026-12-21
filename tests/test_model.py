"""Smoke tests for the model and activations.

These require PyTorch and are skipped automatically when it is not
installed (e.g. in a lightweight CI/docs environment).
"""

import unittest

try:
    import torch

    HAS_TORCH = True
except ImportError:  # pragma: no cover - depends on environment
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
class TestActivations(unittest.TestCase):
    def test_parametric_mish_starts_like_mish(self) -> None:
        from torch.nn import functional as F

        from cardiofusion.activations import ParametricMish

        x = torch.linspace(-3, 3, 13)
        self.assertTrue(torch.allclose(ParametricMish()(x), F.mish(x), atol=1e-3))

    def test_aelu_starts_like_elu_and_is_identity_for_positive(self) -> None:
        from torch.nn import functional as F

        from cardiofusion.activations import AELU

        x = torch.linspace(-3, 3, 13)
        self.assertTrue(torch.allclose(AELU()(x), F.elu(x), atol=1e-3))


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
class TestModelForward(unittest.TestCase):
    def test_forward_shapes_with_fallback_backbone(self) -> None:
        from cardiofusion.config import ModelConfig
        from cardiofusion.model import build_model

        config = ModelConfig(
            num_classes=5,
            image_size=64,
            patch_size=16,
            vit_dim=96,
            vit_depth=1,
            vit_heads=4,
            use_pretrained_backbone=False,
        )
        model = build_model(config)
        model.eval()
        with torch.no_grad():
            output = model(torch.randn(2, 3, 64, 64), return_aux=True)
        self.assertEqual(tuple(output["logits"].shape), (2, 5))
        self.assertEqual(tuple(output["gate"].shape), (5,))

    def test_loss_is_finite_and_backpropagates(self) -> None:
        from cardiofusion.config import ModelConfig
        from cardiofusion.losses import EntropyRegularizedSparseLoss
        from cardiofusion.model import build_model

        config = ModelConfig(
            num_classes=5,
            image_size=64,
            patch_size=16,
            vit_dim=96,
            vit_depth=1,
            vit_heads=4,
            use_pretrained_backbone=False,
        )
        model = build_model(config)
        output = model(torch.randn(4, 3, 64, 64), return_aux=True)
        loss = EntropyRegularizedSparseLoss()(
            output["logits"], torch.tensor([0, 1, 2, 3]), gate=output["gate"]
        )
        self.assertTrue(torch.isfinite(loss))
        loss.backward()


if __name__ == "__main__":
    unittest.main()
