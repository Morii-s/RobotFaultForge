import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'classifier'))

from models.FreqMixer import AxisGroupedFeatureMixer


class ClassifierAxisFeatureTests(unittest.TestCase):
    def test_pair_and_cross_axis_mixer_preserves_feature_shape_and_gradients(self):
        mixer = AxisGroupedFeatureMixer(d_model=16, num_heads=4, dropout=0.0)
        channel_features = torch.randn(2, 12, 3, 5, 16, requires_grad=True)

        output = mixer(channel_features)
        output.square().mean().backward()

        self.assertEqual(tuple(output.shape), (2, 3 * 16))
        self.assertTrue(torch.isfinite(output).all())
        self.assertIsNotNone(channel_features.grad)

    def test_mixer_rejects_non_robot_channel_count(self):
        mixer = AxisGroupedFeatureMixer(d_model=16, num_heads=4)
        with self.assertRaises(ValueError):
            mixer(torch.randn(2, 8, 3, 5, 16))


if __name__ == '__main__':
    unittest.main()
