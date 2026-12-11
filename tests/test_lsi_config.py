import unittest

import numpy as np

from analyses.lsi_analysis import LSIAnalysis, LSIConfig
from core.topology import CompoundType, CompoundTypeRegistry, TopologyFrame
from io_support.input_providers import NullInputProvider


class DummyTrajectory:
    def __init__(self):
        self.box_size = np.array([20.0, 20.0, 20.0], dtype=float)
        self.coords = np.array(
            [
                [10.0, 10.0, 10.0],
                [12.1, 10.0, 10.0],
                [10.0, 12.4, 10.0],
                [10.0, 10.0, 12.9],
                [12.9, 12.9, 10.0],
            ],
            dtype=float,
        )
        compound_type = CompoundType(
            type_id=0,
            key=("O", (), "sites"),
            formula="O",
            canonical_labels=("O1",),
            label_to_local_index={"O1": 0},
            local_bonds=(),
            local_elements=("O",),
            atomic_masses=(16.0,),
        )
        self.topology_registry = CompoundTypeRegistry([compound_type])
        self.topology_frame = TopologyFrame(
            registry=self.topology_registry,
            molecule_atom_ids_by_key={("O", (), "sites"): np.array([[0], [1], [2], [3], [4]], dtype=np.int32)},
            atom_to_type_id=np.array([0, 0, 0, 0, 0], dtype=np.int32),
            atom_to_molecule_index=np.array([0, 1, 2, 3, 4], dtype=np.int32),
            atom_to_local_index=np.array([0, 0, 0, 0, 0], dtype=np.int32),
        )

    def read_frame(self):
        raise ValueError("End of trajectory")


class LSIConfigTests(unittest.TestCase):
    def test_lsi_config_validates_inputs(self):
        LSIConfig(
            compound_index=0,
            site_labels=["O"],
            cutoff=3.7,
            bin_count_local=50,
            histogram_min=0.0,
            histogram_max=0.4,
            output_frame_mean=True,
            optional_threshold=0.13,
        )

        with self.assertRaises(ValueError):
            LSIConfig(compound_index=-1, site_labels=["O"])
        with self.assertRaises(ValueError):
            LSIConfig(compound_index=0, site_labels=[])
        with self.assertRaises(ValueError):
            LSIConfig(compound_index=0, site_labels=["O"], cutoff=0.0)
        with self.assertRaises(ValueError):
            LSIConfig(compound_index=0, site_labels=["O"], bin_count_local=0)
        with self.assertRaises(ValueError):
            LSIConfig(compound_index=0, site_labels=["O"], histogram_min=0.4, histogram_max=0.4)
        with self.assertRaises(ValueError):
            LSIConfig(compound_index=0, site_labels=["O"], optional_threshold=-0.1)

    def test_process_frame_includes_first_neighbor_outside_cutoff(self):
        analysis = LSIAnalysis(DummyTrajectory(), input_provider=NullInputProvider())
        analysis.configure(
            LSIConfig(
                compound_index=0,
                site_labels=["O"],
                cutoff=3.7,
                bin_count_local=10,
                histogram_min=0.0,
                histogram_max=0.4,
                output_frame_mean=True,
            )
        )

        analysis.process_frame()

        self.assertEqual(len(analysis.frame_rows), 1)
        frame, mean_lsi, std_lsi, count = analysis.frame_rows[0]
        self.assertEqual(frame, 1)
        self.assertAlmostEqual(mean_lsi, 0.12419596437396965)
        self.assertAlmostEqual(std_lsi, 0.09288425291790557)
        self.assertEqual(count, 4)
        self.assertEqual(int(analysis.local_hist.counts.sum()), 4)


if __name__ == "__main__":
    unittest.main()
