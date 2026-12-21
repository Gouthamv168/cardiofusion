"""Tests for cardiofusion.config (no PyTorch required)."""

import unittest

from cardiofusion.config import ModelConfig, TrainConfig


class TestModelConfig(unittest.TestCase):
    def test_defaults_are_valid(self) -> None:
        config = ModelConfig().validate()
        self.assertEqual(config.num_classes, 5)
        self.assertEqual(config.num_patches, 49)  # (224 / 32) ** 2

    def test_patch_must_divide_image(self) -> None:
        with self.assertRaises(ValueError):
            ModelConfig(image_size=224, patch_size=30).validate()

    def test_vit_dim_must_divide_by_heads(self) -> None:
        with self.assertRaises(ValueError):
            ModelConfig(vit_dim=190, vit_heads=6).validate()

    def test_round_trip_and_unknown_keys(self) -> None:
        original = ModelConfig(num_classes=5, image_size=224)
        restored = ModelConfig.from_dict({**original.to_dict(), "future_key": 123})
        self.assertEqual(restored, original)

    def test_from_empty_dict_gives_defaults(self) -> None:
        self.assertEqual(ModelConfig.from_dict(None), ModelConfig())
        self.assertEqual(ModelConfig.from_dict({}), ModelConfig())


class TestTrainConfig(unittest.TestCase):
    def test_defaults_are_valid(self) -> None:
        TrainConfig().validate()

    def test_bad_val_fraction_raises(self) -> None:
        with self.assertRaises(ValueError):
            TrainConfig(val_fraction=1.5).validate()


if __name__ == "__main__":
    unittest.main()
