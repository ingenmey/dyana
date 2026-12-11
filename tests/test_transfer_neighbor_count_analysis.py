import io
import tempfile
import unittest
from pathlib import Path

import numpy as np

from core.topology import CompoundType, CompoundTypeRegistry, TopologyFrame
from io_support.console import console
from io_support.output_writer import configure_output, restore_output
from analyses.transfer_neighbor_count_analysis import (
    ObservedSiteConfig,
    TransferNeighborCountAnalysis,
    TransferNeighborCountConfig,
)


class TransferNeighborTrajectory:
    def __init__(self):
        self.box_size = np.full(3, 20.0)
        self.symbols = ["H", "O", "O", "X", "X", "X", "H", "H"]
        self._frames = [
            self._frame([[10.0, 0.0, 0.0], [6.0, 0.0, 0.0], [10.5, 0.0, 0.0]]),
            self._frame([[1.0, 0.0, 0.0], [6.0, 0.0, 0.0], [5.5, 0.0, 0.0]]),
            self._frame([[1.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.5, 0.0, 0.0]]),
        ]
        self.coords = self._frames[0].copy()
        self._frame_index = 0

        proton_type = CompoundType(
            0, ("H", (), "ptnc"), "H", ("H1",), {"H1": 0}, (), ("H",), (1.0,)
        )
        acceptor_type = CompoundType(
            1, ("O", (), "ptnc"), "O", ("O1",), {"O1": 0}, (), ("O",), (16.0,)
        )
        observed_type = CompoundType(
            2, ("X", (), "ptnc"), "X", ("X1",), {"X1": 0}, (), ("X",), (10.0,)
        )
        self.topology_registry = CompoundTypeRegistry([proton_type, acceptor_type, observed_type])
        self.topology_frame = TopologyFrame(
            registry=self.topology_registry,
            molecule_atom_ids_by_key={
                proton_type.key: np.array([[0], [6], [7]], dtype=np.int32),
                acceptor_type.key: np.array([[1], [2]], dtype=np.int32),
                observed_type.key: np.array([[3], [4], [5]], dtype=np.int32),
            },
            atom_to_type_id=np.array([0, 1, 1, 2, 2, 2, 0, 0], dtype=np.int32),
            atom_to_molecule_index=np.array([0, 0, 1, 0, 1, 2, 1, 2], dtype=np.int32),
            atom_to_local_index=np.zeros(8, dtype=np.int32),
        )

    @staticmethod
    def _frame(observed_positions):
        return np.array(
            [
                [0.5, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [5.0, 0.0, 0.0],
                *observed_positions,
                [0.0, 1.0, 0.0],
                [5.0, 0.0, 1.0],
            ],
            dtype=float,
        )

    def read_frame(self):
        self._frame_index += 1
        if self._frame_index >= len(self._frames):
            raise ValueError("End of trajectory")
        self.coords = self._frames[self._frame_index].copy()


class TransferNeighborCountAnalysisTests(unittest.TestCase):
    def setUp(self):
        state = console.capture_state()
        self.addCleanup(console.restore_state, state)
        console.configure(stream=io.StringIO(), log_path=None, use_color=False)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        previous_output = configure_output(self.tmp.name, force_overwrite=True)
        self.addCleanup(restore_output, previous_output)

    def event_file(self, frame=2):
        path = Path(self.tmp.name, "events.csv")
        path.write_text(
            f"# frame;  proton;  donor;  donor_site;  acceptor;  acceptor_site\n{frame};  H[1].H1;  O[1];  O[1].O1;  O[2];  O[2].O1\n",
            encoding="utf-8",
        )
        return str(path)

    def test_config_validation(self):

        with self.assertRaisesRegex(ValueError, "within"):
            TransferNeighborCountConfig(
                "events.csv", 2, [ObservedSiteConfig(2, ["X"], 1.5)], [-3]
            )
        with self.assertRaisesRegex(ValueError, "nearest_count"):
            ObservedSiteConfig(2, ["X"], 1.5, nearest_count=-1)

    def test_profiles_histograms_nearest_neighbors_and_transfer_distances(self):
        analysis = TransferNeighborCountAnalysis(TransferNeighborTrajectory())
        analysis.configure(
            TransferNeighborCountConfig(
                self.event_file(),
                1,
                [ObservedSiteConfig(2, ["X"], 1.5, nearest_count=2)],
                [-1, 0, 1],
            )
        )

        for frame in range(3):
            analysis.process_frame()
            if frame < 2:
                analysis.frame_idx += 1
                analysis.traj.read_frame()
        analysis.postprocess()

        output = Path(self.tmp.name)
        np.testing.assert_allclose(
            np.loadtxt(output / "ptnc_t-1to1_X_[Xo].csv", delimiter=";"),
            [[-1, 0, 1], [0, 1, 2], [1, 1, 0]],
        )
        np.testing.assert_allclose(
            np.loadtxt(output / "ptnc_hist_t-1to1_X_[Xo].csv", delimiter=";"),
            [
                [-1, 0, 1, 1, 0, 0],
                [-1, 1, 0, 0, 1, 1],
                [0, 0, 0, 0, 0, 0],
                [0, 1, 1, 1, 0, 0],
                [0, 2, 0, 0, 1, 1],
                [1, 0, 0, 0, 1, 1],
                [1, 1, 1, 1, 0, 0],
            ],
        )
        np.testing.assert_allclose(
            np.loadtxt(output / "ptnc_nearest_t-1to1_X_[Xo].csv", delimiter=";"),
            [
                [-1, 6, 1, 1, 9.5, 5, 0],
                [0, 1, .5, 0, 5.5, 1, 0],
                [1, 1, 4, 1, 9.5, 5, 0],
            ],
        )
        np.testing.assert_allclose(
            np.loadtxt(output / "ptnc_geometry_t-1to1.csv", delimiter=";"),
            [
                [-1, 5, .5, 4.5, 90, 180],
                [0, 5, .5, 4.5, 90, 180],
                [1, 5, .5, 4.5, 90, 180],
            ],
        )

    def test_nearest_distances_exclude_transfer_participants(self):
        analysis = TransferNeighborCountAnalysis(TransferNeighborTrajectory())
        analysis.configure(
            TransferNeighborCountConfig(
                self.event_file(frame=1),
                0,
                [
                    ObservedSiteConfig(1, ["O"], 20.0, nearest_count=1),
                    ObservedSiteConfig(0, ["H"], 20.0, nearest_count=1),
                ],
                [0],
            )
        )
        analysis.process_frame()
        analysis.postprocess()

        oxygen_data = np.loadtxt(Path(self.tmp.name) / "ptnc_nearest_t0to0_O_[Oo].csv", ndmin=2, delimiter=";")
        self.assertEqual(oxygen_data[0, 0], 0)
        self.assertTrue(np.isnan(oxygen_data[0, 1:]).all())

        hydrogen_data = np.loadtxt(Path(self.tmp.name) / "ptnc_nearest_t0to0_H_[Ho].csv", ndmin=2, delimiter=";")
        np.testing.assert_allclose(hydrogen_data, [[0, 1, 1, 0]])


if __name__ == "__main__":
    unittest.main()
