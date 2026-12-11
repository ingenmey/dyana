import io
import tempfile
import unittest
from pathlib import Path

import numpy as np

from analyses.transfer_sdf_analysis import (
    TransferPSDFAnalysis,
    TransferPSDFConfig,
    TransferSDFAnalysis,
    TransferSDFConfig,
)
from core.topology import CompoundType, CompoundTypeRegistry, TopologyFrame
from io_support.console import console
from io_support.input_providers import NullInputProvider
from io_support.output_writer import configure_output, restore_output


class TransferSDFTrajectory:
    def __init__(self):
        self.symbols = ["H", "O", "O", "H", "H", "K"]
        self.box_size = np.full(3, 20.0)
        self._frames = [
            np.array([[1, 0, 0], [0, 0, 0], [2, 0, 0], [0, 1, 0], [3, 0, 0], [0, 0, 1]], dtype=float),
            np.array([[1.2, 0, 0], [0, 0, 0], [2, 0, 0], [0, 1, 0], [3, 0, 0], [0, 0, 1]], dtype=float),
            np.array([[1.5, 0, 0], [0, 0, 0], [2, 0, 0], [0, 1, 0], [3, 0, 0], [0, 0, 1]], dtype=float),
        ]
        self.coords = self._frames[0].copy()
        self._frame = 0
        types = [
            CompoundType(0, ("H",), "H", ("H1",), {"H1": 0}, (), ("H",), (1.0,)),
            CompoundType(1, ("O",), "O", ("O1",), {"O1": 0}, (), ("O",), (16.0,)),
            CompoundType(2, ("X",), "X", ("X1",), {"X1": 0}, (), ("C",), (12.0,)),
        ]
        registry = CompoundTypeRegistry(types)
        rows = {
            types[0].key: np.array([[0], [3], [4]], dtype=np.int32),
            types[1].key: np.array([[1], [2]], dtype=np.int32),
            types[2].key: np.array([[5]], dtype=np.int32),
        }
        self.topology_registry = registry
        self.topology_frame = TopologyFrame(
            registry,
            rows,
            np.array([0, 1, 1, 0, 0, 2]),
            np.array([0, 0, 1, 1, 2, 0]),
            np.zeros(6, dtype=int),
        )

    def read_frame(self):
        self._frame += 1
        if self._frame >= len(self._frames):
            raise ValueError("End of trajectory")
        self.coords = self._frames[self._frame].copy()


class TransferSDFAnalysisTests(unittest.TestCase):
    def setUp(self):
        state = console.capture_state()
        self.addCleanup(console.restore_state, state)
        self.console_output = io.StringIO()
        console.configure(stream=self.console_output, log_path=None, use_color=False)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        previous = configure_output(self.tmp.name, force_overwrite=True)
        self.addCleanup(restore_output, previous)
        self.events = Path(self.tmp.name, "pccf_transfers_site.csv")
        self.events.write_text(
            "# frame;  proton;  donor;  donor_site;  acceptor;  acceptor_site\n2;  H[1].H1;  O[1].O1;  O[1].O1;  O[2].O1;  O[2].O1\n",
            encoding="utf-8",
        )

    def run_frames(self, analysis):
        for frame in range(3):
            analysis.frame_idx = frame
            analysis.process_frame()
            if frame < 2:
                analysis.traj.read_frame()

    def cube(self, path):
        lines = path.read_text(encoding="ascii").splitlines()
        n_atoms = int(lines[2].split()[0])
        size = int(lines[3].split()[0])
        data = np.fromstring(" ".join(lines[6 + n_atoms:]), sep=" ").reshape((size,) * 3)
        reference = np.array([[float(value) for value in line.split()[2:5]] for line in lines[6:6 + n_atoms]])
        return lines, reference * 0.529177210903, data

    def xyz_coordinates(self, path):
        return np.array([
            [float(value) for value in line.split()[1:]]
            for line in path.read_text(encoding="ascii").splitlines()[2:]
        ])

    def test_transfer_psdf_uses_oxygen_midpoint_axis(self):
        analysis = TransferPSDFAnalysis(TransferSDFTrajectory(), NullInputProvider())
        analysis.configure(TransferPSDFConfig(
            str(self.events), -1, 1, {2: ["X1"]}, half_width=3, resolution=5,
            radial_correction=False, cone_correction=False,
        ))
        self.run_frames(analysis)
        analysis.postprocess()

        path = Path(self.tmp.name, "ptpsdf_t-1to1_X_[X1o].csv")
        self.assertAlmostEqual(np.loadtxt(path, delimiter=";")[:, 2].sum(), 1.0, places=5)
        proton_path, = Path(self.tmp.name).glob("ptpsdf_*_Htr.csv")
        self.assertAlmostEqual(np.loadtxt(proton_path, delimiter=";")[:, 2].sum(), 1.0, places=5)
        outer_path, = Path(self.tmp.name).glob("ptpsdf_*_Hout.csv")
        self.assertAlmostEqual(np.loadtxt(outer_path, delimiter=";")[:, 2].sum(), 1.0, places=5)
        script_path = path.with_name(f"plot_{path.stem}.py")
        script = script_path.read_text(encoding="utf-8")
        compile(script, script_path.name, "exec")
        expected_scale = 6 / (3 * (6 / 5) ** 2)
        self.assertIn("pSDF intensity scale for X_[X1o]", self.console_output.getvalue())
        self.assertIn(f"{expected_scale:.8g} Angstrom^-2", self.console_output.getvalue())

    def test_transfer_psdf_separates_transferred_proton_from_selected_hydrogen(self):
        analysis = TransferPSDFAnalysis(TransferSDFTrajectory(), NullInputProvider())
        analysis.configure(TransferPSDFConfig(
            str(self.events), -1, 1, {0: ["H1"]}, half_width=3, resolution=5,
            radial_correction=False, cone_correction=False,
        ))
        self.run_frames(analysis)
        analysis.postprocess()

        self.assertFalse(any(path.name.endswith("_[H1o].csv") for path in Path(self.tmp.name).glob("ptpsdf_*.csv")))
        for pattern in ("ptpsdf_*_Htr.csv", "ptpsdf_*_Hout.csv"):
            path, = Path(self.tmp.name).glob(pattern)
            self.assertAlmostEqual(np.loadtxt(path, delimiter=";")[:, 2].sum(), 1.0, places=5)

    def test_transfer_psdf_number_density_scale_uses_cylindrical_factor(self):
        analysis = TransferPSDFAnalysis(TransferSDFTrajectory(), NullInputProvider())
        analysis.configure(TransferPSDFConfig(
            str(self.events), -1, 1, {2: ["X1"]}, half_width=3, resolution=5,
            radial_correction=True, cone_correction=True,
        ))
        self.run_frames(analysis)
        analysis.postprocess()

        expected = 1 / (np.pi * (6 / 5) ** 2)
        self.assertIn(f"{expected:.8g} Angstrom^-3", self.console_output.getvalue())

    def test_transfer_sdf_uses_oxygen_pair_reference_and_fixed_fields(self):
        analysis = TransferSDFAnalysis(TransferSDFTrajectory(), NullInputProvider())
        analysis.configure(TransferSDFConfig(
            str(self.events), -1, 1, half_width=3, resolution=4, cut_plane=True,
        ))
        self.run_frames(analysis)
        analysis.postprocess()

        cubes = sorted(Path(self.tmp.name).glob("ptsdf_*.cube"))
        self.assertEqual(len(cubes), 5)
        self.assertTrue(any("Htr" in path.name for path in cubes))
        self.assertTrue(any("Ha" in path.name for path in cubes))
        self.assertTrue(any("_K" in path.name for path in cubes))
        self.assertTrue(any("_O" in path.name for path in cubes))
        self.assertTrue(any("_H" in path.name for path in cubes))
        reference_file, = Path(self.tmp.name).glob("ptsdf_ref_*.csv")
        reference_xyz, = Path(self.tmp.name).glob("ptsdf_ref_*.xyz")
        self.assertEqual(len(list(Path(self.tmp.name).glob("ptsdf_cut_*.csv"))), 5)
        lines, cube_reference, _ = self.cube(cubes[0])
        self.assertEqual(int(lines[2].split()[0]), 3)
        self.assertEqual([int(lines[index].split()[0]) for index in range(6, 9)], [1, 8, 8])
        self.assertAlmostEqual(np.linalg.norm(cube_reference[0] - cube_reference[1]), 1.0, places=5)
        self.assertAlmostEqual(np.linalg.norm(cube_reference[1] - cube_reference[2]), 2.0, places=5)
        stats = reference_file.read_text(encoding="utf-8")
        self.assertIn("donor_H-O-O_angle", stats)
        np.testing.assert_allclose(
            self.xyz_coordinates(reference_xyz),
            [[-1, 1, 0], [-1, 0, 0], [1, 0, 0]],
        )
        for suffix in ("_O.cube", "_H.cube"):
            path, = [path for path in cubes if path.name.endswith(suffix)]
            self.assertFalse(np.any(self.cube(path)[2]))

    def test_transfer_sdf_atomic_fields_exclude_the_transfer_complex(self):
        traj = TransferSDFTrajectory()
        traj.symbols.extend(("H", "O"))
        surroundings = np.array([[1.0, 2.0, 0.0], [1.0, -2.0, 0.0]])
        traj._frames = [np.vstack((frame, surroundings)) for frame in traj._frames]
        traj.coords = traj._frames[0].copy()
        analysis = TransferSDFAnalysis(traj, NullInputProvider())
        analysis.configure(TransferSDFConfig(
            str(self.events), -1, 1, half_width=3, resolution=4,
        ))
        self.run_frames(analysis)
        analysis.postprocess()

        voxel_volume = (6 / 4) ** 3
        for suffix in ("_O.cube", "_H.cube"):
            path, = [path for path in Path(self.tmp.name).glob("ptsdf_*.cube") if path.name.endswith(suffix)]
            self.assertAlmostEqual(self.cube(path)[2].sum() * voxel_volume, 1.0)

    def test_transfer_sdf_acceptor_reference_records_donor_hydrogen(self):
        traj = TransferSDFTrajectory()
        for frame in traj._frames:
            frame[4] = [2.0, 1.0, 0.0]
        traj.coords = traj._frames[0].copy()
        analysis = TransferSDFAnalysis(traj, NullInputProvider())
        analysis.configure(TransferSDFConfig(
            str(self.events), -1, 1, half_width=3, resolution=4, reference_side="acceptor",
        ))
        self.run_frames(analysis)
        analysis.postprocess()

        self.assertEqual(len(list(Path(self.tmp.name).glob("ptsdf_*_Hd.cube"))), 1)
        self.assertFalse(list(Path(self.tmp.name).glob("ptsdf_*_Ha.cube")))
        reference_xyz, = Path(self.tmp.name).glob("ptsdf_ref_*.xyz")
        np.testing.assert_allclose(
            self.xyz_coordinates(reference_xyz),
            [[-1, 1, 0], [-1, 0, 0], [1, 0, 0]],
        )
        stats, = Path(self.tmp.name).glob("ptsdf_ref_*.csv")
        self.assertIn("acceptor_H-O-O_angle", stats.read_text(encoding="utf-8"))

    def test_transfer_sdf_rejects_invalid_outer_hydrogen_references(self):
        for position in ([-1, 0, 0], [0, 2, 0]):
            with self.subTest(position=position):
                traj = TransferSDFTrajectory()
                for frame in traj._frames:
                    frame[3] = position
                traj.coords = traj._frames[0].copy()
                analysis = TransferSDFAnalysis(traj, NullInputProvider())
                analysis.configure(TransferSDFConfig(
                    str(self.events), -1, 1, half_width=3, resolution=4,
                ))
                self.run_frames(analysis)
                analysis.postprocess()
                self.assertFalse(list(Path(self.tmp.name).glob("ptsdf_*.cube")))

    def test_transfer_sdf_reference_respects_minimum_image(self):
        traj = TransferSDFTrajectory()
        reference = np.array([
            [0.5, 0, 0], [19.5, 0, 0], [1.5, 0, 0],
            [19.5, 1, 0], [2.5, 0, 0], [0.5, 0, 1],
        ])
        traj._frames = [reference.copy() for _ in traj._frames]
        traj.coords = reference.copy()
        analysis = TransferSDFAnalysis(traj, NullInputProvider())
        analysis.configure(TransferSDFConfig(
            str(self.events), -1, 1, half_width=3, resolution=4,
        ))
        self.run_frames(analysis)
        analysis.postprocess()

        reference_xyz, = Path(self.tmp.name).glob("ptsdf_ref_*.xyz")
        np.testing.assert_allclose(
            self.xyz_coordinates(reference_xyz),
            [[-1, 1, 0], [-1, 0, 0], [1, 0, 0]],
        )

    def test_transfer_sdf_reference_preserves_mean_water_angle(self):
        traj = TransferSDFTrajectory()
        for frame, angle in zip(traj._frames, (100.0, 110.0, 120.0)):
            radians = np.radians(angle)
            frame[3] = [np.cos(radians), np.sin(radians), 0.0]
            frame[4] = [2.0 - np.cos(radians), np.sin(radians), 0.0]
        traj.coords = traj._frames[0].copy()
        analysis = TransferSDFAnalysis(traj, NullInputProvider())
        analysis.configure(TransferSDFConfig(
            str(self.events), -1, 1, half_width=3, resolution=4,
        ))
        self.run_frames(analysis)
        analysis.postprocess()

        reference_xyz, = Path(self.tmp.name).glob("ptsdf_ref_*.xyz")
        donor_h, donor_o, acceptor_o = self.xyz_coordinates(reference_xyz)
        first = donor_h - donor_o
        second = acceptor_o - donor_o
        angle = np.degrees(np.arccos(np.dot(first, second) / np.linalg.norm(first) / np.linalg.norm(second)))
        self.assertAlmostEqual(angle, 110.0, places=6)

    def test_event_and_window_validation(self):
        analysis = TransferPSDFAnalysis(TransferSDFTrajectory(), NullInputProvider())
        analysis.configure(TransferPSDFConfig(str(self.events), -1, 0, {2: ["X1"]}))
        loop = analysis.prompt_frame_loop_config()
        self.assertEqual((loop.start_frame, loop.nframes, loop.frame_stride), (1, 2, 1))
        with self.assertRaisesRegex(ValueError, "oxygen"):
            invalid = self.events.with_name("invalid.csv")
            invalid.write_text("# frame;  proton;  donor;  donor_site;  acceptor;  acceptor_site\n2;  H[1].H1;  H[2].H1;  H[2].H1;  O[2].O1;  O[2].O1\n", encoding="utf-8")
            TransferPSDFAnalysis(TransferSDFTrajectory(), NullInputProvider()).configure(
                TransferPSDFConfig(str(invalid), 0, 0, {2: ["X1"]})
            )
        with self.assertRaisesRegex(ValueError, "start_offset"):
            TransferPSDFConfig(str(self.events), 2, -2, {2: ["X1"]})


if __name__ == "__main__":
    unittest.main()
