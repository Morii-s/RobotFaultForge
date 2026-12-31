import sys
import unittest
from pathlib import Path
from types import MethodType

import torch
import numpy as np
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'generator'))

from DiffusionFreeGuidence.Unet1D_fre import UNet1D_fre
from GaussianDiffusion import GaussianDiffusion1D_cls_free
from common.fault_data import detect_constant_condition_channels


class GeneratorConditioningTests(unittest.TestCase):
    def test_guidance_uses_a_deterministic_conditional_prediction(self):
        model = object.__new__(UNet1D_fre)
        nn.Module.__init__(model)
        drop_probabilities = []

        def fake_forward(self, values, timesteps, classes, cond_drop_prob=None):
            drop_probabilities.append(cond_drop_prob)
            return torch.full_like(values, float(cond_drop_prob))

        model.forward = MethodType(fake_forward, model)
        values = torch.zeros((2, 3, 4))
        timesteps = torch.zeros((2,), dtype=torch.long)
        classes = torch.zeros((2, 4))

        guided = model.forward_with_cond_scale(
            values, timesteps, classes, cond_scale=3.0
        )

        self.assertEqual(drop_probabilities, [0.0, 1.0])
        torch.testing.assert_close(guided, torch.full_like(values, -2.0))

    def test_constant_channel_detection_is_condition_specific(self):
        values = np.asarray([
            [[0.25, 0.1], [0.25, 0.2]],
            [[0.25, 0.3], [0.25, 0.4]],
            [[0.1, 0.75], [0.2, 0.75]],
            [[0.3, 0.75], [0.4, 0.75]],
            [[0.1, 0.2], [0.3, 0.4]],
            [[0.5, 0.6], [0.7, 0.8]],
        ], dtype=np.float32)
        labels = np.asarray([
            [0.0, 1.0], [0.0, 1.0],
            [1.0, 0.0], [1.0, 0.0],
            [1.0, 1.0], [1.0, 1.0],
        ], dtype=np.float32)

        constraints = detect_constant_condition_channels(values, labels)

        np.testing.assert_array_equal(
            constraints['mask'],
            [[True, False], [False, True]],
        )

    def test_constant_channel_loss_uses_conditioned_training_path(self):
        class DropoutProbe(nn.Module):
            def __init__(self):
                super().__init__()
                self.drop_probabilities = []
                self.batch_sizes = []

            def forward(self, values, timesteps, classes, cond_drop_prob=None):
                self.drop_probabilities.append(cond_drop_prob)
                self.batch_sizes.append(values.shape[0])
                return torch.zeros_like(values)

        model = DropoutProbe()
        diffusion = GaussianDiffusion1D_cls_free(
            model,
            seq_length=4,
            channels=2,
            timesteps=4,
            zero_channel_loss_weight=1.0,
            condition_channel_loss_labels=np.asarray([
                [0.0, 1.0], [1.0, 0.0],
            ]),
            condition_channel_loss_mask=np.asarray([
                [True, False], [False, True],
            ]),
        )
        values = torch.zeros((3, 2, 4))
        classes = torch.tensor([
            [0.0, 1.0],
            [1.0, 0.0],
            [1.0, 1.0],
        ])

        loss = diffusion(values, classes=classes)

        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(model.drop_probabilities, [None, 0.0])
        self.assertEqual(model.batch_sizes, [3, 2])


if __name__ == '__main__':
    unittest.main()
