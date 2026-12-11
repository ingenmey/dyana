import unittest

import numpy as np

from analyses.adf_analysis import ADF, ADFConfig
from analyses.common.channel_specs import AngleSpec
from core.topology import CompoundType, CompoundTypeRegistry, TopologyFrame
from io_support.input_providers import NullInputProvider


class DummyTrajectory:
    def __init__(self):
        self.box_size = np.array([10.0, 10.0, 10.0], dtype=float)
        self.coords = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [2.0, 1.0, 0.0],
            ],
            dtype=float,
        )
        ref_type = CompoundType(
            type_id=0,
            key=("H2O", (), "ref"),
            formula="H2O",
            canonical_labels=("H1", "O1"),
            label_to_local_index={"H1": 0, "O1": 1},
            local_bonds=((0, 1),),
            local_elements=("H", "O"),
            atomic_masses=(1.0, 16.0),
        )
        obs_type = CompoundType(
            type_id=1,
            key=("OH", (), "obs"),
            formula="OH",
            canonical_labels=("H1", "O1"),
            label_to_local_index={"H1": 0, "O1": 1},
            local_bonds=((0, 1),),
            local_elements=("H", "O"),
            atomic_masses=(1.0, 16.0),
        )
        self.topology_registry = CompoundTypeRegistry([ref_type, obs_type])
        self.topology_frame = TopologyFrame(
            registry=self.topology_registry,
            molecule_atom_ids_by_key={
                ref_type.key: np.array([[1, 0]], dtype=np.int32),
                obs_type.key: np.array([[3, 2]], dtype=np.int32),
            },
            atom_to_type_id=np.array([0, 0, 1, 1], dtype=np.int32),
            atom_to_molecule_index=np.array([0, 0, 0, 0], dtype=np.int32),
            atom_to_local_index=np.array([1, 0, 1, 0], dtype=np.int32),
        )


def build_angle_spec(**overrides):
    values = dict(
        obs_compound_index=1,
        ref_base_source="r",
        ref_tip_source="r",
        ref_base_labels=["O"],
        ref_tip_labels=["H"],
        obs_base_source="o",
        obs_tip_source="o",
        obs_base_labels=["O"],
        obs_tip_labels=["H"],
        bin_count=18,
    )
    values.update(overrides)
    return AngleSpec(**values)


class ADFConfigTests(unittest.TestCase):
    def test_adf_config_validates_inputs(self):
        ADFConfig(ref_compound_index=0, axis=build_angle_spec())

        with self.assertRaises(ValueError):
            ADFConfig(ref_compound_index=-1, axis=build_angle_spec())
        with self.assertRaises(ValueError):
            build_angle_spec(ref_base_source="x")

    def test_process_frame_records_right_angle(self):
        analysis = ADF(DummyTrajectory(), input_provider=NullInputProvider())
        analysis.configure(ADFConfig(ref_compound_index=0, axis=build_angle_spec()))

        analysis.process_frame()

        self.assertEqual(analysis.hist.counts.sum(), 1.0)
        self.assertEqual(int(np.argmax(analysis.hist.counts)), 9)


if __name__ == "__main__":
    unittest.main()
