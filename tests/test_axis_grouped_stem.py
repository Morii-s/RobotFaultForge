import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'generator'))

from DiffusionFreeGuidence.Unet1D_fre import AxisGroupedStem, UNet1D_fre


class AxisGroupedStemTests(unittest.TestCase):
    def test_stem_encodes_six_pairs_and_returns_unet_width(self):
        stem = AxisGroupedStem(dim=32)
        values = torch.randn(2, 12, 48, requires_grad=True)

        output = stem(values)
        output.square().mean().backward()

        self.assertEqual(tuple(output.shape), (2, 32, 48))
        self.assertTrue(torch.isfinite(output).all())
        self.assertIsNotNone(values.grad)

    def test_unet_toggle_preserves_default_and_enables_grouped_path(self):
        baseline = UNet1D_fre(
            dim=32,
            dim_mults=(1, 2),
            cond_drop_prob=0.2,
            channels=12,
            length=48,
            condition_dim=4,
            use_axis_grouped_stem=False,
        )
        grouped = UNet1D_fre(
            dim=32,
            dim_mults=(1, 2),
            cond_drop_prob=0.2,
            channels=12,
            length=48,
            condition_dim=4,
            use_axis_grouped_stem=True,
        )

        self.assertIsNone(baseline.axis_grouped_stem)
        self.assertIsNotNone(grouped.axis_grouped_stem)
        with self.assertRaises(ValueError):
            UNet1D_fre(
                dim=32,
                dim_mults=(1, 2),
                channels=14,
                length=48,
                condition_dim=4,
                use_axis_grouped_stem=True,
            )


if __name__ == '__main__':
    unittest.main()
