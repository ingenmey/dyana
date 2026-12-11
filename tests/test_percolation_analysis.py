import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from core.topology import CompoundType, CompoundTypeRegistry, TopologyFrame
from analyses.common.base_analysis import FrameLoopConfig
from io_support.input_providers import NullInputProvider
from analyses.percolation_analysis import (
    PercolationAnalysis,
    PercolationCompoundSelection,
    PercolationConfig,
    _fit_power_law,
)


class PercolationTrajectory:
    def __init__(self):
        self.box_size = np.array([20.0, 20.0, 20.0], dtype=float)
        self.coords = np.array(
            [
                [0.9, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [2.5, 0.0, 0.0],
                [1.6, 0.0, 0.0],
                [4.1, 0.0, 0.0],
                [3.2, 0.0, 0.0],
            ],
            dtype=float,
        )

        compound_type = CompoundType(
            type_id=0,
            key=("HO", (), "percolation"),
            formula="HO",
            canonical_labels=("H1", "O1"),
            label_to_local_index={"H1": 0, "O1": 1},
            local_bonds=((0, 1),),
            local_elements=("H", "O"),
            atomic_masses=(1.0, 16.0),
        )
        self.topology_registry = CompoundTypeRegistry([compound_type])
        self.topology_frame = TopologyFrame(
            registry=self.topology_registry,
            molecule_atom_ids_by_key={
                compound_type.key: np.array([[0, 1], [2, 3], [4, 5]], dtype=np.int32),
            },
            atom_to_type_id=np.array([0, 0, 0, 0, 0, 0], dtype=np.int32),
            atom_to_molecule_index=np.array([0, 0, 1, 1, 2, 2], dtype=np.int32),
            atom_to_local_index=np.array([0, 1, 0, 1, 0, 1], dtype=np.int32),
        )

    def rebuild_topology(self):
        return None

    def read_frame(self):
        raise ValueError("End of trajectory")


class PeriodicPercolationTrajectory:
    def __init__(self):
        self.box_size = np.array([10.0, 10.0, 10.0], dtype=float)
        self.coords = np.array(
            [
                [9.5, 0.0, 0.0],
                [0.2, 0.0, 0.0],
                [0.5, 0.0, 0.0],
                [9.8, 0.0, 0.0],
            ],
            dtype=float,
        )

        compound_type = CompoundType(
            type_id=0,
            key=("HO", (), "periodic"),
            formula="HO",
            canonical_labels=("H1", "O1"),
            label_to_local_index={"H1": 0, "O1": 1},
            local_bonds=((0, 1),),
            local_elements=("H", "O"),
            atomic_masses=(1.0, 16.0),
        )
        self.topology_registry = CompoundTypeRegistry([compound_type])
        self.topology_frame = TopologyFrame(
            registry=self.topology_registry,
            molecule_atom_ids_by_key={
                compound_type.key: np.array([[0, 1], [2, 3]], dtype=np.int32),
            },
            atom_to_type_id=np.array([0, 0, 0, 0], dtype=np.int32),
            atom_to_molecule_index=np.array([0, 0, 1, 1], dtype=np.int32),
            atom_to_local_index=np.array([0, 1, 0, 1], dtype=np.int32),
        )

    def rebuild_topology(self):
        return None

    def read_frame(self):
        raise ValueError("End of trajectory")


class DirectionalPercolationTrajectory:
    def __init__(self):
        self.box_size = np.full(3, 20.0)
        self.coords = np.array(
            [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [1.4, 0.0, 0.0], [1.9, 0.0, 0.0], [2.8, 0.0, 0.0]]
        )
        seed_type = CompoundType(
            0, ("O", (), "seed"), "O", ("O1",), {"O1": 0}, (), ("O",), (16.0,)
        )
        donor_type = CompoundType(
            1, ("HO", (), "donor"), "HO", ("H1", "O1"), {"H1": 0, "O1": 1}, ((0, 1),),
            ("H", "O"), (1.0, 16.0),
        )
        self.topology_registry = CompoundTypeRegistry([seed_type, donor_type])
        self.topology_frame = TopologyFrame(
            registry=self.topology_registry,
            molecule_atom_ids_by_key={
                seed_type.key: np.array([[0]], dtype=np.int32),
                donor_type.key: np.array([[1, 2], [3, 4]], dtype=np.int32),
            },
            atom_to_type_id=np.array([0, 1, 1, 1, 1], dtype=np.int32),
            atom_to_molecule_index=np.array([0, 0, 0, 1, 1], dtype=np.int32),
            atom_to_local_index=np.array([0, 0, 1, 0, 1], dtype=np.int32),
        )


def parse_numeric_table(text):
    rows = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        rows.append([float(value) for value in stripped.split(";")])
    return np.array(rows, dtype=float)


class PercolationAnalysisTests(unittest.TestCase):
    def build_config(self, **overrides):
        config = PercolationConfig(
            compounds=[PercolationCompoundSelection(compound_index=0, acceptor_labels=["O"], proton_labels=["H"])],
            cutoff=1.0,
            max_depth=2,
            direction=0,
            fit_min_depth=1,
            fit_max_depth=-1,
        )
        values = vars(config).copy()
        values.update(overrides)
        return PercolationConfig(**values)

    def test_percolation_config_validates_inputs(self):
        self.build_config()
        PercolationConfig(
            compounds=[PercolationCompoundSelection(compound_index=0, acceptor_labels=["O"], proton_labels=[])],
            cutoff=1.0,
            max_depth=2,
            fit_min_depth=1,
            fit_max_depth=-1,
        )
        PercolationConfig(
            compounds=[PercolationCompoundSelection(compound_index=0, acceptor_labels=[], proton_labels=["H"])],
            cutoff=1.0,
            max_depth=2,
            fit_min_depth=1,
            fit_max_depth=-1,
        )

        with self.assertRaises(ValueError):
            PercolationConfig(compounds=[], cutoff=1.0, max_depth=2)
        with self.assertRaises(ValueError):
            PercolationCompoundSelection(compound_index=0, acceptor_labels=[], proton_labels=[])
        with self.assertRaises(ValueError):
            self.build_config(cutoff=0.0)
        with self.assertRaises(ValueError):
            self.build_config(max_depth=0)
        with self.assertRaises(ValueError):
            self.build_config(fit_min_depth=0)
        with self.assertRaises(ValueError):
            self.build_config(fit_min_depth=2, fit_max_depth=1)
        with self.assertRaises(ValueError):
            self.build_config(direction=3)
        with self.assertRaises(ValueError):
            self.build_config(restrict_seeds=True)
        with self.assertRaises(ValueError):
            self.build_config(restrict_seeds=True, seed_compound_indices=[1])

    def test_power_law_fit_and_insufficient_data(self):
        slope, intercept = _fit_power_law([1.0, 2.0, 4.0], [1.0, 4.0, 16.0])
        self.assertAlmostEqual(slope, 2.0)
        self.assertAlmostEqual(intercept, 0.0)

        slope, intercept = _fit_power_law([1.0, 2.0], [0.0, 3.0])
        self.assertTrue(np.isnan(slope))
        self.assertTrue(np.isnan(intercept))

    def test_restricted_acceptor_to_donor_path_follows_accepted_bonds(self):
        compounds = [
            PercolationCompoundSelection(0, ["O"], []),
            PercolationCompoundSelection(1, ["O"], ["H"]),
        ]
        values = dict(
            compounds=compounds,
            restrict_seeds=True,
            seed_compound_indices=[0],
            cutoff=0.6,
            max_depth=2,
            fit_min_depth=1,
        )

        acidic = PercolationAnalysis(DirectionalPercolationTrajectory())
        acidic.configure(PercolationConfig(direction=1, **values))
        acidic.process_frame()
        np.testing.assert_array_equal(acidic.reach_counts, [0, 0])

        alkaline = PercolationAnalysis(DirectionalPercolationTrajectory())
        alkaline.configure(PercolationConfig(direction=2, **values))
        alkaline.process_frame()
        np.testing.assert_array_equal(alkaline.reach_counts, [1, 1])
        np.testing.assert_array_equal(alkaline.depth_counts, [1, 1])
        self.assertEqual(alkaline.total_seeds, 1)

    def test_run_writes_directed_reachability_metrics(self):
        analysis = PercolationAnalysis(PercolationTrajectory(), input_provider=NullInputProvider())
        analysis.configure(self.build_config(direction=1, fit_min_depth=1))
        analysis.configure_frame_loop(FrameLoopConfig(start_frame=1, nframes=1, frame_stride=1, update_compounds=False))
        with tempfile.TemporaryDirectory() as tmp:
            cwd = os.getcwd()
            try:
                os.chdir(tmp)
                analysis.run()
                result = Path("perc_don-acc_HO_HO_[Oa]_[Hd].csv")
                pathway_result = Path("perc_reach_don-acc_HO_HO_[Oa]_[Hd].csv")
                data = parse_numeric_table(result.read_text(encoding="utf-8"))
                pathway_data = parse_numeric_table(pathway_result.read_text(encoding="utf-8"))
            finally:
                os.chdir(cwd)

        np.testing.assert_allclose(
            data,
            [
                [0.0, 0.0, 1.0, 0.0],
                [1.0, 2.0 / 3.0, 5.0 / 3.0, 1.6],
                [2.0, 1.0 / 3.0, 2.0, 3.2],
            ],
            atol=1e-6,
        )
        np.testing.assert_allclose(
            pathway_data,
            [[1.0, 2.0, 2.0 / 3.0], [2.0, 1.0, 1.0 / 3.0]],
            atol=1e-6,
        )
        self.assertEqual((analysis.out_degree_sum, analysis.out_degree_count), (2.0, 3))
        self.assertEqual((analysis.in_degree_sum, analysis.in_degree_count), (2.0, 3))
        self.assertEqual((analysis.out_degree2_count, analysis.out_branch_count), (0, 0))
        self.assertEqual((analysis.in_degree2_count, analysis.in_branch_count), (0, 0))

    def test_run_writes_undirected_network_metrics(self):
        analysis = PercolationAnalysis(PercolationTrajectory(), input_provider=NullInputProvider())
        analysis.configure(self.build_config(direction=0, fit_min_depth=1))
        analysis.configure_frame_loop(FrameLoopConfig(start_frame=1, nframes=1, frame_stride=1, update_compounds=False))
        with tempfile.TemporaryDirectory() as tmp:
            cwd = os.getcwd()
            try:
                os.chdir(tmp)
                analysis.run()
                result = Path("perc_undir_HO_HO_[Oa]_[Hd].csv")
                pathway_result = Path("perc_reach_undir_HO_HO_[Oa]_[Hd].csv")
                data = parse_numeric_table(result.read_text(encoding="utf-8"))
                pathway_data = parse_numeric_table(pathway_result.read_text(encoding="utf-8"))
            finally:
                os.chdir(cwd)

        np.testing.assert_allclose(
            data,
            [
                [0.0, 0.0, 1.0, 0.0],
                [1.0, 4.0 / 3.0, 7.0 / 3.0, 1.6],
                [2.0, 2.0 / 3.0, 3.0, 3.2],
            ],
            atol=1e-6,
        )
        np.testing.assert_allclose(
            pathway_data,
            [[1.0, 3.0, 1.0], [2.0, 2.0, 2.0 / 3.0]],
            atol=1e-6,
        )
        self.assertEqual((analysis.degree_sum, analysis.degree_count), (4.0, 3))
        self.assertEqual((analysis.degree2_count, analysis.branch_count), (1, 0))
        self.assertEqual((analysis.loop_density_sum, analysis.loop_density_count), (0.0, 1))

    def test_r_n_respects_minimum_image_in_undirected_mode(self):
        analysis = PercolationAnalysis(PeriodicPercolationTrajectory(), input_provider=NullInputProvider())
        analysis.configure(self.build_config(max_depth=1, fit_min_depth=1, cutoff=0.8))
        analysis.configure_frame_loop(FrameLoopConfig(start_frame=1, nframes=1, frame_stride=1, update_compounds=False))

        with tempfile.TemporaryDirectory() as tmp:
            cwd = os.getcwd()
            try:
                os.chdir(tmp)
                analysis.run()
                result = Path("perc_undir_HO_HO_[Oa]_[Hd].csv")
                self.assertTrue(result.exists())
                data = parse_numeric_table(result.read_text(encoding="utf-8"))
            finally:
                os.chdir(cwd)

        np.testing.assert_allclose(
            data,
            [
                [0.0, 0.0, 1.0, 0.0],
                [1.0, 1.0, 2.0, 0.4],
            ],
            atol=1e-6,
        )


if __name__ == "__main__":
    unittest.main()
