import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from analyses.hbond_analysis import HBondAnalysis, HBondConfig, _correlate
from core.topology import CompoundType, CompoundTypeRegistry, TopologyFrame
from analyses.common.base_analysis import FrameLoopConfig
from io_support.console import console
from io_support.input_providers import NullInputProvider
from io_support.output_writer import configure_output, restore_output


class HBondTrajectory:
    def __init__(self, frames, species=None):
        self.frames = np.asarray(frames, dtype=float)
        self.coords = self.frames[0].copy()
        self.box_size = np.full(3, 20.0)
        self.position = 0
        species = species or [
            ("H", ("H1",), ("H",), [[1]]),
            ("O", ("O1",), ("O",), [[0], [2]]),
        ]
        types, molecules = [], {}
        atom_type = np.zeros(len(self.coords), dtype=int)
        atom_molecule = atom_type.copy()
        atom_local = atom_type.copy()
        for index, (formula, labels, elements, rows) in enumerate(species):
            compound = CompoundType(
                index, (formula, index), formula, labels,
                {label: i for i, label in enumerate(labels)}, (), elements,
                tuple(1.0 for _ in labels),
            )
            types.append(compound)
            molecules[compound.key] = np.asarray(rows, dtype=int)
            for molecule, row in enumerate(rows):
                atom_type[row] = index
                atom_molecule[row] = molecule
                atom_local[row] = np.arange(len(row))
        self.topology_frame = TopologyFrame(
            CompoundTypeRegistry(types), molecules, atom_type, atom_molecule, atom_local,
        )

    def read_frame(self):
        self.position += 1
        if self.position == len(self.frames):
            raise ValueError("End of trajectory")
        self.coords = self.frames[self.position].copy()


class HBondAnalysisTests(unittest.TestCase):
    def setUp(self):
        state = console.capture_state()
        self.addCleanup(console.restore_state, state)
        self.log = io.StringIO()
        console.configure(stream=self.log, log_path=None, use_color=False)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        previous = configure_output(self.tmp.name, force_overwrite=True)
        self.addCleanup(restore_output, previous)

    def analysis(self, frames=None, species=None, **overrides):
        config = dict(donor_sites={1: ["O"]}, acceptor_sites={1: ["O"]}, proton_sites={0: ["H"]})
        config.update(overrides)
        trajectory = HBondTrajectory(frames if frames is not None else [[[0, 0, 0], [1, 0, 0], [2.8, 0, 0]]], species)
        analysis = HBondAnalysis(trajectory, NullInputProvider())
        analysis.configure(HBondConfig(**config))
        return analysis

    def run_analysis(self, analysis, stride=1):
        analysis.configure_frame_loop(FrameLoopConfig(nframes=-1, frame_stride=stride, update_compounds=True))
        previous = configure_output(self.tmp.name, force_overwrite=True)
        try:
            analysis.run()
            return np.loadtxt(Path(self.tmp.name, "hbond_O_O_H_[Od_Oa_Hp].csv"), ndmin=2, delimiter=";")
        finally:
            restore_output(previous)

    def test_reversal_preserves_bridge_but_splits_directed_bond(self):
        frames = [[[0, 0, 0], [x, 0, 0], [2.8, 0, 0]] for x in (1, 1.8, 1)]
        for mode, expected in (("bridge", [1, 1, 1]), ("directed", [1, 0, 1])):
            with self.subTest(mode=mode):
                analysis = self.analysis(frames, bond_identity=mode)
                data = self.run_analysis(analysis)
                np.testing.assert_allclose(data[:, 1], expected)
                np.testing.assert_allclose(data[:, 2], 1 - np.asarray(expected))

    def test_hydrogen_replacement_creates_another_identity(self):
        species = [("H", ("H1",), ("H",), [[1], [3]]), ("O", ("O1",), ("O",), [[0], [2]])]
        frames = [
            [[0, 0, 0], [1, 0, 0], [2.8, 0, 0], [0, 1, 0]],
            [[0, 0, 0], [0, 1, 0], [2.8, 0, 0], [1, 0, 0]],
        ]
        for mode in ("bridge", "directed"):
            data = self.run_analysis(self.analysis(frames, species, bond_identity=mode))
            np.testing.assert_allclose(data[:, 1:], [[1, 0], [0, 1]])

    def test_periodic_geometry(self):
        data = self.run_analysis(self.analysis([[[19, 0, 0], [0, 0, 0], [1.8, 0, 0]]]))
        np.testing.assert_allclose(data, [[0, 1, 0]])

    def test_unassigned_hydrogen_breaks_bond_but_not_proximity(self):
        frames = [[[0, 0, 0], [x, 0, 0], [2.8, 0, 0]] for x in (1, 1.4, 1)]
        analysis = self.analysis(frames, assignment_cutoff=1.2)
        data = self.run_analysis(analysis)
        np.testing.assert_allclose(data[:, 1], [1, 0, 1.5])
        np.testing.assert_allclose(data[:, 2], [0, .75, 0])

    def test_original_pair_proximity_survives_transfer_to_third_site(self):
        species = [("H", ("H1",), ("H",), [[1]]), ("O", ("O1",), ("O",), [[0], [2], [3]])]
        frames = [[[0, 0, 0], h, [2.8, 0, 0], [10, 0, 0]] for h in ([1, 0, 0], [10, 1, 0])]
        analysis = self.analysis(frames, species)
        data = self.run_analysis(analysis)
        np.testing.assert_allclose(data[:, 1:], [[1, 0], [0, 2]])

    def test_shell_departure_and_return_are_intermittent(self):
        frames = [[[0, 0, 0], [1, 0, 0], [x, 0, 0]] for x in (2.8, 6, 2.8)]
        data = self.run_analysis(self.analysis(frames))
        np.testing.assert_allclose(data[:, 1], [1, 0, 1.5])
        np.testing.assert_allclose(data[:, 2], 0)

    def test_distance_and_angle_hysteresis_preserve_established_bonds(self):
        frames = [[[0, 0, 0], [1, 0, 0], [x, 0, 0]] for x in (3.6, 2.8, 3.6, 4, 3.6)]
        distance_data = self.run_analysis(
            self.analysis(frames, distance_break=3.8, hydrogen_break=2.8)
        )
        angle_frames = [
            [[0, 0, 0], [np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle)), 0], [2.8, 0, 0]]
            for angle in (35, 0, 35, 50, 35)
        ]
        angle_data = self.run_analysis(self.analysis(angle_frames, angle_break=40))
        np.testing.assert_allclose(distance_data[:, 1], [1, .625, 0, 0, 0])
        np.testing.assert_allclose(angle_data[:, 1], distance_data[:, 1])

    def test_fft_matches_direct_origin_sums_and_pools_before_normalizing(self):
        bonds = {(0, 1, 2): [(0, 2), (4, 5)], (2, 3, 0): [(1, 4)], (0, 4, 5): [(0, 1)]}
        neighbors = {(0, 2): [(0, 5)], (0, 5): [(0, 2), (4, 5)]}
        h = np.array([[1, 1, 0, 0, 1], [0, 1, 1, 1, 0], [1, 0, 0, 0, 0]])
        H = np.array([[1, 1, 1, 1, 1], [1, 1, 1, 1, 1], [1, 1, 0, 0, 1]])
        expected_c, expected_n = [], []
        for lag in range(5):
            origin = h[:, :5-lag]
            scale = (5-lag) * h.sum() / 5
            expected_c.append(np.sum(origin * h[:, lag:]) / scale)
            expected_n.append(np.sum(origin * (H[:, lag:] - h[:, lag:])) / scale)
        c, n = _correlate(bonds, neighbors, 5, 5)
        np.testing.assert_allclose(c, expected_c)
        np.testing.assert_allclose(n, expected_n)

    def test_stride_sets_physical_time_and_does_not_compress_missing_bonds(self):
        frames = [[[0, 0, 0], [1, 0, 0], [2.8, 0, 0]]] * 6
        data = self.run_analysis(self.analysis(frames, frame_time_fs=500), stride=2)
        np.testing.assert_allclose(data[:, 0], [0, 1, 2])
        np.testing.assert_allclose(data[:, 1:], [[1, 0]] * 3)

    def test_kinetic_fit_and_diagnostics_use_physical_units_and_fit_window(self):
        analysis = self.analysis(frame_time_fs=500, fit_start_ps=1, fit_end_ps=4)
        analysis.frame_stride = 2
        analysis.processed_frames = 7
        analysis.bond_intervals[(0, 1, 2)] = [(0, 7)]
        analysis.neighbor_intervals[(0, 2)] = [(0, 7)]
        n = np.array([0, .2, .1, .3, .2, .1, .1])
        c = np.ones(7)
        for i in range(6):
            c[i+1] = c[i] - .2*c[i] + .1*n[i]
        c[-1] = 0  # This endpoint is outside the chosen fit window.
        with patch("analyses.hbond_analysis._correlate", return_value=(c, n)):
            analysis.postprocess()
        data = np.loadtxt(Path(self.tmp.name) / "hbond_fit_O_O_H_[Od_Oa_Hp].csv", delimiter=";")
        np.testing.assert_allclose(data[:, 3], [0, 1, 1, 1, 1, 0])
        np.testing.assert_allclose(data[:, 2], .2*c[:-1] - .1*n[:-1], atol=1e-6)
        np.testing.assert_allclose(data[1:5, 1], data[1:5, 2], atol=1e-6)

    def test_empty_bonds_and_insufficient_fit_data(self):
        analysis = self.analysis([[[0, 0, 0], [0, 1, 0], [2.8, 0, 0]]])
        analysis.configure_frame_loop(FrameLoopConfig(nframes=1))
        analysis.run()
        self.assertFalse((Path(self.tmp.name) / "hbond_O_O_H_[Od_Oa_Hp].csv").exists())
        data = self.run_analysis(self.analysis())
        np.testing.assert_allclose(data, [[0, 1, 0]])
        self.assertFalse((Path(self.tmp.name) / "hbond_fit_O_O_H_[Od_Oa_Hp].csv").exists())

    def test_config_validation(self):
        for override in (
            {"donor_sites": {}}, {"proton_sites": {-1: ["H"]}}, {"acceptor_sites": {1: []}},
            {"bond_identity": "molecule"}, {"assignment_cutoff": 0}, {"angle_cutoff": 181},
            {"distance_break": 3}, {"hydrogen_break": 2}, {"angle_break": 20},
            {"angle_break": 181}, {"corr_depth": 0}, {"frame_time_fs": np.nan},
            {"fit_start_ps": -1}, {"fit_end_ps": 0}, {"fit_end_ps": np.inf},
        ):
            with self.subTest(override=override), self.assertRaises(ValueError):
                self.analysis(**override)

if __name__ == "__main__":
    unittest.main()
