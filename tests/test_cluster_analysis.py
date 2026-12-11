import io
import tempfile
import unittest
from pathlib import Path

import numpy as np

from analyses.cluster_analysis import ClusterAnalysis, ClusterCompoundSpec, ClusterConfig, ClusterCutoffSpec
from core.topology import CompoundType, CompoundTypeRegistry, TopologyFrame
from io_support.console import console
from io_support.output_writer import configure_output, restore_output


class DummyTrajectory:
    def __init__(self):
        self.box_size = np.array([10.0, 10.0, 10.0])
        self.coords = np.array([
            [0.2, 0.0, 0.0],
            [5.0, 0.0, 0.0],
            [9.5, 0.0, 0.0],
            [5.9, 0.0, 0.0],
        ])
        na_type = CompoundType(
            0, ("Na", (), "na"), "Na", ("Na1",), {"Na1": 0}, (), ("Na",), (22.99,),
        )
        cl_type = CompoundType(
            1, ("Cl", (), "cl"), "Cl", ("Cl1",), {"Cl1": 0}, (), ("Cl",), (35.45,),
        )
        self.topology_frame = TopologyFrame(
            CompoundTypeRegistry([na_type, cl_type]),
            {
                na_type.key: np.array([[0], [1]], dtype=np.int32),
                cl_type.key: np.array([[2], [3]], dtype=np.int32),
            },
            np.array([0, 0, 1, 1], dtype=np.int32),
            np.array([0, 1, 0, 1], dtype=np.int32),
            np.zeros(4, dtype=np.int32),
        )

    def read_frame(self):
        raise ValueError("End of trajectory")


class ClusterAnalysisTests(unittest.TestCase):
    def setUp(self):
        state = console.capture_state()
        self.addCleanup(console.restore_state, state)
        console.configure(stream=io.StringIO(), log_path=None, use_color=False)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        previous = configure_output(self.tmp.name, force_overwrite=True)
        self.addCleanup(restore_output, previous)

    def config(self, **overrides):
        values = dict(
            selected_compounds=[
                ClusterCompoundSpec(0, ["Na"]),
                ClusterCompoundSpec(1, ["Cl"]),
            ],
            cutoffs=[ClusterCutoffSpec(0, "Na", 1, "Cl", 1.5)],
            hash_graphs=False,
            compute_cacf=False,
            compute_errors=True,
        )
        values.update(overrides)
        return ClusterConfig(**values)

    def test_config_validation(self):
        with self.assertRaises(ValueError):
            ClusterConfig(selected_compounds=[], cutoffs=[])
        with self.assertRaises(ValueError):
            ClusterConfig(
                selected_compounds=[ClusterCompoundSpec(0, ["Na"]), ClusterCompoundSpec(1, ["Cl"])],
                cutoffs=[],
            )
        with self.assertRaises(ValueError):
            self.config(save_whole_molecules=True)

    def test_periodic_clusters_and_population_outputs(self):
        analysis = ClusterAnalysis(DummyTrajectory())
        analysis.configure(self.config())
        analysis.process_frame()
        analysis.processed_frames = 1
        analysis.postprocess()

        occurrences = np.loadtxt(Path(self.tmp.name) / "cluster_occurrences.csv", dtype=str, ndmin=2, delimiter=";")
        populations = np.loadtxt(Path(self.tmp.name) / "cluster_populations.csv", dtype=str, ndmin=2, delimiter=";")
        sizes = np.loadtxt(Path(self.tmp.name) / "cluster_size.csv", ndmin=2, delimiter=";")
        self.assertEqual(occurrences[0, 0].strip(), "1-Na-1_2-Cl-1")
        np.testing.assert_allclose(occurrences[0, 1:-1].astype(float), [2, 0, 2, 0])
        self.assertEqual(populations[0, 0].strip(), "1-Na-1_2-Cl-1")
        np.testing.assert_allclose(populations[0, 1:-1].astype(float), [0, 1, 0, 1, 0])
        np.testing.assert_allclose(sizes, [[1, 1, 0, 1, 0]])

    def test_cluster_autocorrelation_tracks_persistent_instances(self):
        trajectory = DummyTrajectory()
        analysis = ClusterAnalysis(trajectory)
        analysis.configure(self.config(compute_cacf=True, corr_depth=2))
        analysis.process_frame()
        analysis.processed_frames += 1
        trajectory.coords[2, 0] = 3.0
        analysis.process_frame()
        analysis.processed_frames += 1
        analysis.postprocess()

        data = np.loadtxt(Path(self.tmp.name) / "cluster_cacf_c0001.csv", delimiter=";")
        np.testing.assert_allclose(data, [[0, 1], [1, 2 / 3]], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
