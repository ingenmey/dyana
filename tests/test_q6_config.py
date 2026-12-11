import unittest

import numpy as np

from analyses.common.pair_selectors import ObservedAtomGroupSpec, PairSelectorSpec
from analyses.q6_analysis import Q6Analysis, Q6Config
from core.topology import CompoundType, CompoundTypeRegistry, TopologyFrame
from io_support.input_providers import NullInputProvider


class DummyTrajectory:
    def __init__(self):
        self.box_size = np.array([20.0, 20.0, 20.0], dtype=float)
        self.coords = np.array(
            [
                [10.0, 10.0, 10.0],
                [11.0, 11.0, 11.0],
                [9.0, 9.0, 11.0],
                [9.0, 11.0, 9.0],
                [11.0, 9.0, 9.0],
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


class SparseDummyTrajectory(DummyTrajectory):
    def __init__(self):
        super().__init__()
        self.coords = np.array(
            [
                [10.0, 10.0, 10.0],
                [11.0, 10.0, 10.0],
                [10.0, 11.0, 10.0],
                [10.0, 10.0, 11.0],
                [16.0, 16.0, 16.0],
            ],
            dtype=float,
        )


class Q6ConfigTests(unittest.TestCase):
    def build_config(self, **overrides):
        config = dict(
            compound_index=0,
            selector=PairSelectorSpec(
                ref_labels=["O"],
                observed_groups=[ObservedAtomGroupSpec(compound_index=0, labels=["O"])],
                min_rank=1,
                max_rank=4,
            ),
            ignore_if_fewer_within_cutoff=False,
            bin_count_local=50,
        )
        config.update(overrides)
        return Q6Config(**config)

    def test_q6_config_validates_inputs(self):
        self.build_config()

        with self.assertRaises(ValueError):
            self.build_config(compound_index=-1)
        with self.assertRaises(ValueError):
            self.build_config(
                ignore_if_fewer_within_cutoff=True,
                selector=PairSelectorSpec(
                    ref_labels=["O"],
                    observed_groups=[ObservedAtomGroupSpec(compound_index=0, labels=["O"])],
                    min_rank=1,
                    max_rank=4,
                ),
            )
        with self.assertRaises(ValueError):
            self.build_config(bin_count_local=0)

    def test_process_frame_calculates_q6_qbar6_and_global_q6(self):
        analysis = Q6Analysis(DummyTrajectory(), input_provider=NullInputProvider())
        analysis.configure(self.build_config(bin_count_local=1000))

        analysis.process_frame()

        self.assertEqual(int(analysis.q6_local_hist.counts.sum()), 5)
        self.assertAlmostEqual(analysis.q6_local_hist.counts[466:468].sum(), 4.0)
        self.assertAlmostEqual(analysis.q6_local_hist.counts[628:630].sum(), 1.0)
        self.assertEqual(int(analysis.qbar6_local_hist.counts.sum()), 5)
        self.assertAlmostEqual(analysis.qbar6_local_hist.counts[93:95].sum(), 5.0)
        self.assertAlmostEqual(analysis.global_q6_rows[0][1], 0.0932988114)

    def test_sparse_cutoff_shells_can_be_used_or_ignored(self):
        selector = PairSelectorSpec(
            ref_labels=["O"],
            observed_groups=[ObservedAtomGroupSpec(compound_index=0, labels=["O"])],
            min_distance=0.0,
            max_distance=1.5,
            min_rank=1,
            max_rank=4,
        )
        for ignore_sparse, expected_sites in ((False, 4), (True, 0)):
            with self.subTest(ignore_sparse=ignore_sparse):
                analysis = Q6Analysis(SparseDummyTrajectory(), input_provider=NullInputProvider())
                analysis.configure(
                    self.build_config(
                        selector=selector,
                        ignore_if_fewer_within_cutoff=ignore_sparse,
                        bin_count_local=10,
                    )
                )

                analysis.process_frame()

                self.assertEqual(int(analysis.q6_local_hist.counts.sum()), expected_sites)
                self.assertEqual(int(analysis.qbar6_local_hist.counts.sum()), expected_sites)
                self.assertEqual(len(analysis.global_q6_rows), int(not ignore_sparse))


if __name__ == "__main__":
    unittest.main()
