import io
import tempfile
import unittest
from pathlib import Path

import numpy as np

from analyses.common.base_analysis import FrameLoopConfig
from analyses.transfer_xyz_analysis import TransferXYZAnalysis, TransferXYZConfig
from core.topology import CompoundType, CompoundTypeRegistry, TopologyFrame
from io_support.console import console
from io_support.output_writer import configure_output, restore_output


class TransferXYZTrajectory:
    def __init__(self):
        self.box_size = np.full(3, 20.0)
        self.symbols = ["H", "O", "H", "O", "H", "K", "H", "H", "O"]
        base = np.array([
            [1, 0, 0], [0, 0, 0], [19, 0, 0], [2, 0, 0], [3, 0, 0],
            [10, 10, 10], [10, 10, 10], [10, 10, 10], [10, 10, 10],
        ], dtype=float)
        near = base.copy()
        near[0] = [1.2, 0, 0]
        near[5] = [1, 2, 0]
        near[6:9] = [[2, 2.8, 0], [3, 2, 0], [2, 2, 0]]
        self._frames = [base, near, base]
        self.coords = base.copy()
        self._frame_index = 0

        proton = CompoundType(0, ("H",), "H", ("H1",), {"H1": 0}, (), ("H",), (1.0,))
        hydroxyl = CompoundType(
            1, ("HO",), "HO", ("O1", "H1"), {"O1": 0, "H1": 1}, ((0, 1),), ("O", "H"), (16.0, 1.0)
        )
        potassium = CompoundType(2, ("K",), "K", ("K1",), {"K1": 0}, (), ("K",), (39.0,))
        water = CompoundType(
            3, ("H2O",), "H2O", ("H1", "H2", "O1"),
            {"H1": 0, "H2": 1, "O1": 2}, ((0, 2), (1, 2)), ("H", "H", "O"), (1.0, 1.0, 16.0)
        )
        self.topology_registry = CompoundTypeRegistry([proton, hydroxyl, potassium, water])
        self.topology_frame = TopologyFrame(
            self.topology_registry,
            {
                proton.key: np.array([[0]], dtype=np.int32),
                hydroxyl.key: np.array([[1, 2], [3, 4]], dtype=np.int32),
                potassium.key: np.array([[5]], dtype=np.int32),
                water.key: np.array([[6, 7, 8]], dtype=np.int32),
            },
            np.array([0, 1, 1, 1, 1, 2, 3, 3, 3], dtype=np.int32),
            np.array([0, 0, 0, 1, 1, 0, 0, 0, 0], dtype=np.int32),
            np.array([0, 0, 1, 0, 1, 0, 0, 1, 2], dtype=np.int32),
        )

    def read_frame(self):
        self._frame_index += 1
        if self._frame_index >= len(self._frames):
            raise ValueError("End of trajectory")
        self.coords = self._frames[self._frame_index].copy()

    def rewind_to_first_frame(self):
        self._frame_index = 0
        self.coords = self._frames[0].copy()

    def are_connected(self, coord_i, coord_j, symbol_i, symbol_j):
        delta = coord_i - coord_j
        distance = np.linalg.norm(delta - self.box_size * np.round(delta / self.box_size))
        return distance * distance if {symbol_i, symbol_j} == {"H", "O"} and distance < 1.3 else False


class TransferXYZAnalysisTests(unittest.TestCase):
    def setUp(self):
        state = console.capture_state()
        self.addCleanup(console.restore_state, state)
        console.configure(stream=io.StringIO(), log_path=None, use_color=False)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        previous = configure_output(self.tmp.name, force_overwrite=True)
        self.addCleanup(restore_output, previous)

    def test_writes_one_fixed_neighbor_trajectory_per_event(self):
        event_file = Path(self.tmp.name, "events.csv")
        event_file.write_text(
            "# frame;  proton;  donor;  donor_site;  acceptor;  acceptor_site\n2;  H[1].H1;  HO[1];  HO[1].O1;  HO[2];  HO[2].O1\n"
            "2;  H[1].H1;  HO[2];  HO[2].O1;  HO[1];  HO[1].O1\n",
            encoding="utf-8",
        )

        analysis = TransferXYZAnalysis(TransferXYZTrajectory())
        analysis.configure(TransferXYZConfig(str(event_file), 1, 3.0, 3.0, [2]))
        analysis.configure_frame_loop(FrameLoopConfig(1, 3, 1, False))
        analysis.run()

        path = Path(self.tmp.name, "ptxyz_event0001.xyz")
        self.assertTrue(Path(self.tmp.name, "ptxyz_event0002.xyz").exists())
        lines = path.read_text(encoding="utf-8").splitlines()
        self.assertEqual([int(lines[index]) for index in (0, 11, 22)], [9, 9, 9])
        self.assertEqual(analysis._written_frames.tolist(), [3, 3])
        self.assertIn("offset 0", lines[12])
        self.assertEqual(lines[2][0], "H")
        np.testing.assert_allclose([float(value) for value in lines[2].split()[1:]], [0, 0, 0])
        np.testing.assert_allclose([float(value) for value in lines[13].split()[1:]], [0.2, 0, 0])
        self.assertEqual(
            [line.split()[0] for line in lines[2:11]],
            ["H", "O", "H", "O", "H", "H", "H", "K", "O"],
        )

    def test_uses_separate_oxygen_and_cation_cutoffs(self):
        event_file = Path(self.tmp.name, "events.csv")
        event_file.write_text("# frame;  proton;  donor;  donor_site;  acceptor;  acceptor_site\n2;  H[1].H1;  HO[1];  HO[1].O1;  HO[2];  HO[2].O1\n", encoding="utf-8")

        analysis = TransferXYZAnalysis(TransferXYZTrajectory())
        analysis.configure(TransferXYZConfig(str(event_file), 0, 1.5, 2.5, [2]))
        analysis.configure_frame_loop(FrameLoopConfig(2, 1, 1, False))
        analysis.run()

        lines = Path(self.tmp.name, "ptxyz_event0001.xyz").read_text(encoding="utf-8").splitlines()
        self.assertEqual(int(lines[0]), 6)
        self.assertEqual([line.split()[0] for line in lines[2:]], ["H", "O", "H", "O", "H", "K"])

    def test_can_recenter_every_frame_on_transferred_proton(self):
        event_file = Path(self.tmp.name, "events.csv")
        event_file.write_text("# frame;  proton;  donor;  donor_site;  acceptor;  acceptor_site\n2;  H[1].H1;  HO[1];  HO[1].O1;  HO[2];  HO[2].O1\n", encoding="utf-8")

        analysis = TransferXYZAnalysis(TransferXYZTrajectory())
        analysis.configure(TransferXYZConfig(str(event_file), 1, 3.0, 3.0, [2], True))
        analysis.configure_frame_loop(FrameLoopConfig(1, 3, 1, False))
        analysis.run()

        lines = Path(self.tmp.name, "ptxyz_event0001.xyz").read_text(encoding="utf-8").splitlines()
        np.testing.assert_allclose([float(value) for value in lines[13].split()[1:]], [0, 0, 0])


if __name__ == "__main__":
    unittest.main()
