import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from analyses.charge_msd_analysis import ChargeMSDAnalysis, ChargeMSDConfig
from analyses.common.base_analysis import FrameLoopConfig
from core.topology import CompoundType, CompoundTypeRegistry, TopologyFrame
from io_support.console import console
from io_support.input_providers import NullInputProvider
from io_support.output_writer import configure_output, restore_output


class ChargeTrajectory:
    def __init__(self, proton_positions):
        self.box_size = np.full(3, 20.0)
        self._frames = [self._frame(positions) for positions in proton_positions]
        self.coords = self._frames[0].copy()
        self._frame = 0

        proton_type = CompoundType(
            0, ("H3", (), "protons"), "H3", ("H1", "H2", "H3"),
            {"H1": 0, "H2": 1, "H3": 2}, (), ("H", "H", "H"), (1.0, 1.0, 1.0),
        )
        acceptor_type = CompoundType(
            1, ("O", (), "acceptors"), "O", ("O1",), {"O1": 0}, (), ("O",), (16.0,),
        )
        self.topology_registry = CompoundTypeRegistry((proton_type, acceptor_type))
        self.topology_frame = TopologyFrame(
            self.topology_registry,
            {
                proton_type.key: np.array([[0, 1, 2]], dtype=np.int32),
                acceptor_type.key: np.array([[3], [4]], dtype=np.int32),
            },
            np.array([0, 0, 0, 1, 1], dtype=np.int32),
            np.array([0, 0, 0, 0, 1], dtype=np.int32),
            np.array([0, 1, 2, 0, 0], dtype=np.int32),
        )

    @staticmethod
    def _frame(proton_x):
        return np.array([
            [proton_x[0], 0.0, 0.0],
            [proton_x[1], 0.0, 0.0],
            [proton_x[2], 0.0, 0.0],
            [19.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ])

    def read_frame(self):
        self._frame += 1
        if self._frame >= len(self._frames):
            raise ValueError("End of trajectory")
        self.coords = self._frames[self._frame].copy()


class ChargeMSDAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.frames = [(18.8, 19.2, 1.1), (19.1, 0.8, 1.2), (19.1, 0.8, 1.2)]
        self.config = ChargeMSDConfig(
            proton_sites={0: ["H"]},
            acceptor_sites={1: ["O"]},
            neutral_proton_counts={1: 1},
            corr_depth=2,
            frame_time_fs=1000.0,
            write_charge_trajectories=True,
        )

    def test_config_validates_inputs(self):
        with self.assertRaises(ValueError):
            ChargeMSDConfig({}, {1: ["O"]}, {1: 1})
        with self.assertRaises(ValueError):
            ChargeMSDConfig({0: ["H"]}, {1: ["O"]}, {})
        with self.assertRaises(ValueError):
            ChargeMSDConfig({0: ["H"]}, {1: ["O"]}, {1: -1})
        with self.assertRaises(ValueError):
            ChargeMSDConfig({0: ["H"]}, {1: ["O"]}, {1: 1}, corr_depth=0)
        with self.assertRaises(ValueError):
            ChargeMSDConfig({0: ["H"]}, {1: ["O"]}, {1: 1}, frame_time_fs=0)

    def test_setup_reports_current_assignment_limitations(self):
        output = io.StringIO()
        state = console.capture_state()
        analysis = ChargeMSDAnalysis(ChargeTrajectory([self.frames[0]]), NullInputProvider())
        try:
            console.configure(stream=output, log_path=None, use_color=False)
            with patch.object(analysis, "prompt_config", return_value=self.config):
                analysis.setup()
        finally:
            console.restore_state(state)

        self.assertIn("Different acceptor atomic radii", output.getvalue())
        self.assertIn("free-floating protons", output.getvalue())

    def test_periodic_hop_is_recorded_in_the_current_frame_and_msd(self):
        analysis = ChargeMSDAnalysis(ChargeTrajectory(self.frames), NullInputProvider())
        analysis.configure(self.config)
        analysis.configure_frame_loop(FrameLoopConfig(
            start_frame=1, nframes=3, frame_stride=1, update_compounds=False,
        ))
        output = io.StringIO()
        state = console.capture_state()

        with tempfile.TemporaryDirectory() as tmp:
            previous_output = configure_output(tmp, force_overwrite=True)
            try:
                console.configure(stream=output, log_path=None, use_color=False)
                analysis.run()
                msd = np.loadtxt(Path(tmp, "cmsd_O_H3_[Oa_Hp].csv"), delimiter=";")
                trajectory = Path(tmp, "cmsd_traj_O_H3_[Oa_Hp].csv").read_text(encoding="utf-8")
            finally:
                restore_output(previous_output)
                console.restore_state(state)

        np.testing.assert_allclose(msd[:, 0], [0.0, 1.0, 2.0])
        np.testing.assert_allclose(msd[:, 1], [0.0, 2.0, 4.0])
        np.testing.assert_array_equal(msd[:, 3], [3, 2, 1])
        self.assertTrue(np.isnan(msd[:, 2]).all())
        records = [line.split(";") for line in trajectory.splitlines() if line and not line.startswith("#")]
        self.assertEqual([int(record[1]) for record in records], [1, 2, 3])
        self.assertEqual([int(record[4]) for record in records], [1, 2, 2])
        np.testing.assert_allclose([float(record[5]) for record in records], [19.0, 21.0, 21.0])

    def test_charge_trajectory_output_can_be_disabled(self):
        values = vars(self.config).copy()
        values["write_charge_trajectories"] = False
        analysis = ChargeMSDAnalysis(ChargeTrajectory(self.frames), NullInputProvider())
        analysis.configure(ChargeMSDConfig(**values))
        analysis.configure_frame_loop(FrameLoopConfig(
            start_frame=1, nframes=3, frame_stride=1, update_compounds=False,
        ))

        with tempfile.TemporaryDirectory() as tmp:
            previous_output = configure_output(tmp, force_overwrite=True)
            try:
                analysis.run()
                self.assertTrue(Path(tmp, "cmsd_O_H3_[Oa_Hp].csv").exists())
                self.assertFalse(Path(tmp, "cmsd_traj_O_H3_[Oa_Hp].csv").exists())
            finally:
                restore_output(previous_output)


if __name__ == "__main__":
    unittest.main()
