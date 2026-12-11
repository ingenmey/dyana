import unittest

from analyses.common.channel_specs import DistanceSpec
from analyses.rdf_analysis import RDFConfig


class RDFConfigTests(unittest.TestCase):
    def test_rdf_config_validates_inputs(self):
        RDFConfig(
            ref_compound_index=0,
            axis=DistanceSpec(
                obs_compound_index=0,
                ref_labels=["O"],
                obs_labels=["H"],
            ),
        )

        with self.assertRaises(ValueError):
            RDFConfig(
                ref_compound_index=-1,
                axis=DistanceSpec(
                    obs_compound_index=0,
                    ref_labels=["O"],
                    obs_labels=["H"],
                ),
            )
        with self.assertRaises(ValueError):
            DistanceSpec(
                obs_compound_index=0,
                ref_labels=[],
                obs_labels=["H"],
            )
        with self.assertRaises(ValueError):
            DistanceSpec(
                obs_compound_index=0,
                ref_labels=["O"],
                obs_labels=["H"],
                max_distance=0.0,
            )


if __name__ == "__main__":
    unittest.main()
