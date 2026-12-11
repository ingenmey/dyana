import unittest

from analyses.cdf_analysis import CDFConfig
from analyses.common.channel_specs import DistanceSpec


class CDFConfigTests(unittest.TestCase):
    def test_cdf_config_validates_tuple_mode(self):
        axis = DistanceSpec(obs_compound_index=1, ref_labels=["O"], obs_labels=["H"])
        CDFConfig(ref_compound_index=0, x_axis=axis, y_axis=axis)

        with self.assertRaises(ValueError):
            CDFConfig(ref_compound_index=0, x_axis=axis, y_axis=axis, tuple_mode="diagonal")
        with self.assertRaises(ValueError):
            CDFConfig(
                ref_compound_index=0,
                x_axis=axis,
                y_axis=axis,
                exclude_identical_contexts=True,
            )


if __name__ == "__main__":
    unittest.main()
