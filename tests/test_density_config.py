import unittest

from analyses.density_analysis import DensityConfig


class DensityConfigTests(unittest.TestCase):
    def test_density_config_validates_inputs(self):
        DensityConfig(axis="z", step_size=0.1, per_compound_normalization=False)

        with self.assertRaises(ValueError):
            DensityConfig(axis="q", step_size=0.1)
        with self.assertRaises(ValueError):
            DensityConfig(axis="z", step_size=0.0)

if __name__ == "__main__":
    unittest.main()
