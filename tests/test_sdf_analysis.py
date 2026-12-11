import io
import tempfile
import unittest
from pathlib import Path

import numpy as np

from analyses.sdf_analysis import SDFAnalysis, SDFConfig
from core.topology import CompoundType, CompoundTypeRegistry, TopologyFrame
from analyses.common.base_analysis import FrameLoopConfig
from io_support.console import console
from io_support.input_providers import NullInputProvider
from io_support.output_writer import configure_output, restore_output


ANGSTROM_PER_BOHR = 0.529177210903


def topology_for(species, n_atoms):
    types, molecules = [], {}
    atom_type = np.full(n_atoms, -1, dtype=int)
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
    return TopologyFrame(CompoundTypeRegistry(types), molecules, atom_type, atom_molecule, atom_local)


class SDFTrajectory:
    def __init__(self, coords, species, box=20):
        self.coords = np.asarray(coords, dtype=float)
        self.box_size = np.full(3, box, dtype=float)
        self.topology_frame = topology_for(species, len(self.coords))

    def read_frame(self):
        raise ValueError("End of trajectory")


class SDFAnalysisTests(unittest.TestCase):
    def setUp(self):
        state = console.capture_state()
        self.addCleanup(console.restore_state, state)
        self.log = io.StringIO()
        console.configure(stream=self.log, log_path=None, use_color=False)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        previous = configure_output(self.tmp.name, force_overwrite=True)
        self.addCleanup(restore_output, previous)

    def make_analysis(self, coords, species, observed, **options):
        trajectory = SDFTrajectory(coords, species)
        analysis = SDFAnalysis(trajectory, NullInputProvider())
        config = dict(
            ref_compound_index=0, reference_atoms=("O1", "H1", "H2"),
            observed_sites=observed, half_width=2, resolution=4,
        )
        config.update(options)
        analysis.configure(SDFConfig(**config))
        return analysis

    def cube(self):
        path, = Path(self.tmp.name).glob("sdf_*.cube")
        lines = path.read_text(encoding="ascii").splitlines()
        n_atoms = int(lines[2].split()[0])
        size = int(lines[3].split()[0])
        data = np.fromstring(" ".join(lines[6 + n_atoms:]), sep=" ").reshape((size,) * 3)
        return lines, data

    def test_rotating_periodic_reference_and_xy_cut(self):
        species = [
            ("H2O", ("O1", "H1", "H2"), ("O", "H", "H"), [[0, 1, 2]]),
            ("X", ("X1",), ("C",), [[3]]),
        ]
        analysis = self.make_analysis(
            [[19, 19, 19], [0, 19, 19], [19, 0, 19], [0, 0, 19]],
            species, {1: ["X1"]}, cut_plane=True,
        )
        analysis.process_frame()
        analysis.traj.coords = np.array([[10, 10, 10], [10, 11, 10], [9, 10, 10], [9, 11, 10]], dtype=float)
        analysis.process_frame()
        analysis.postprocess()

        lines, field = self.cube()
        self.assertAlmostEqual(field.sum(), 1)
        self.assertEqual(np.count_nonzero(field), 8)
        np.testing.assert_allclose(field[2:4, 2:4, 1:3], .125)
        np.testing.assert_allclose([float(x) for x in lines[2].split()[1:]], [-1.5 / ANGSTROM_PER_BOHR] * 3, atol=1e-6)
        np.testing.assert_allclose([float(x) for x in lines[4].split()[1:]], [0, 1 / ANGSTROM_PER_BOHR, 0], atol=1e-6)
        cut_path, = Path(self.tmp.name).glob("sdf_cut_*.csv")
        cut = np.loadtxt(cut_path, delimiter=";")
        self.assertEqual(cut.shape, (16, 3))
        np.testing.assert_allclose(cut[:, 2].reshape(4, 4).T, field[:, :, 1:3].mean(axis=2))

    def test_reference_molecule_exclusion_and_relative_normalization(self):
        species = [("H2O", ("O1", "H1", "H2"), ("O", "H", "H"), [[0, 1, 2], [3, 4, 5]])]
        coords = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [2, 0, 0], [3, 0, 0], [2, 1, 0]]
        analysis = self.make_analysis(coords, species, {0: ["O1"]}, relative_density=True)
        analysis.process_frame()
        analysis.postprocess()
        _, field = self.cube()
        self.assertAlmostEqual(field.sum(), 20**3, places=3)

    def test_self_mode_counts_all_selected_sites(self):
        species = [("H2O", ("O1", "H1", "H2"), ("O", "H", "H"), [[0, 1, 2]])]
        analysis = self.make_analysis(
            [[0, 0, 0], [1, 0, 0], [0, 1, 0]], species, {0: ["H"]}, self_mode=True,
        )
        analysis.configure_frame_loop(FrameLoopConfig(nframes=1))
        analysis.run()
        _, field = self.cube()
        self.assertAlmostEqual(field.sum(), 2)

    def test_missing_observed_type_and_degenerate_reference_stay_in_denominator(self):
        species = [
            ("H2O", ("O1", "H1", "H2"), ("O", "H", "H"), [[0, 1, 2]]),
            ("X", ("X1",), ("C",), [[3]]),
        ]
        analysis = self.make_analysis([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], species, {1: ["X1"]})
        analysis.process_frame()
        analysis.traj.topology_frame = topology_for(species[:1], 4)
        analysis.process_frame()
        analysis.traj.coords[1] = analysis.traj.coords[0]
        analysis.process_frame()
        analysis.postprocess()
        _, field = self.cube()
        self.assertAlmostEqual(field.sum(), .5)

    def test_odd_grid_cut_samples_central_layer(self):
        species = [
            ("H2O", ("O1", "H1", "H2"), ("O", "H", "H"), [[0, 1, 2]]),
            ("X", ("X1",), ("C",), [[3]]),
        ]
        analysis = self.make_analysis(
            [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0]],
            species, {1: ["X1"]}, resolution=5, cut_plane=True,
        )
        analysis.process_frame()
        analysis.postprocess()
        _, field = self.cube()
        cut_path, = Path(self.tmp.name).glob("sdf_cut_*.csv")
        cut = np.loadtxt(cut_path, delimiter=";")
        np.testing.assert_allclose(cut[:, 2].reshape(5, 5).T, field[:, :, 2], atol=1e-6)

    def test_two_atom_axis_works_across_periodic_boundary_and_rotation(self):
        species = [
            ("HO", ("O1", "H1"), ("O", "H"), [[0, 1]]),
            ("K", ("K1",), ("K",), [[2]]),
        ]
        analysis = self.make_analysis(
            [[19, 0, 0], [0, 0, 0], [0, 1, 0]], species, {1: ["K1"]},
            reference_atoms=("O1", "H1"),
        )
        analysis.process_frame()
        analysis.traj.coords = np.array([[10, 10, 10], [10, 11, 10], [9, 11, 10]], dtype=float)
        analysis.process_frame()
        analysis.postprocess()

        path, = Path(self.tmp.name).glob("sdf_axial_*.csv")
        data = np.loadtxt(path, delimiter=";")
        self.assertFalse(list(Path(self.tmp.name).glob("*.cube")))
        self.assertEqual(data.shape, (16, 3))
        np.testing.assert_allclose(data[(data[:, 0] == 1.5) & (data[:, 1] == 1.25), 2], 1 / (1.25 * np.pi), atol=1e-6)

    def test_axial_plot_overlays_groups_in_one_panel(self):
        species = [
            ("HO", ("O1", "H1"), ("O", "H"), [[0, 1]]),
            ("K", ("K1",), ("K",), [[2]]),
            ("C", ("C1",), ("C",), [[3]]),
        ]
        analysis = self.make_analysis(
            [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], species,
            {1: ["K1"], 2: ["C1"]}, reference_atoms=("O1", "H1"),
        )
        analysis.process_frame()
        analysis.postprocess()

        script_path = Path(self.tmp.name) / "plot_sdf_axial.py"
        script = script_path.read_text(encoding="utf-8")
        self.assertEqual(len(list(Path(self.tmp.name).glob("sdf_axial_*.csv"))), 2)
        compile(script, "plot_sdf_axial.py", "exec")

    def test_axial_self_and_relative_exclusion(self):
        species = [("HO", ("O1", "H1"), ("O", "H"), [[0, 1], [2, 3]])]
        coords = [[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]]
        analysis = self.make_analysis(coords, species, {0: ["O1"]}, reference_atoms=("O1", "H1"), relative_density=True)
        analysis.process_frame()
        analysis.postprocess()
        path, = Path(self.tmp.name).glob("sdf_axial_relative_*.csv")
        data = np.loadtxt(path, delimiter=";")
        shell_volumes = np.pi * np.diff(np.linspace(0, 2, 5)**2)
        self.assertAlmostEqual(np.sum(data[:, 2].reshape(4, 4).T * shell_volumes[None, :]), 20**3, places=3)

        analysis = self.make_analysis(coords, species, {0: ["H1"]}, reference_atoms=("O1", "H1"), self_mode=True)
        analysis.process_frame()
        analysis.postprocess()
        path, = [path for path in Path(self.tmp.name).glob("sdf_axial_*.csv") if "relative" not in path.stem]
        data = np.loadtxt(path, delimiter=";")
        self.assertAlmostEqual(np.sum(data[:, 2].reshape(4, 4).T * shell_volumes[None, :]), 1, places=5)

    def test_degenerate_two_atom_axis_is_skipped(self):
        species = [("HO", ("O1", "H1"), ("O", "H"), [[0, 1]])]
        analysis = self.make_analysis(
            [[0, 0, 0], [0, 0, 0]], species, {0: ["H1"]}, reference_atoms=("O1", "H1"),
        )
        analysis.process_frame()
        analysis.postprocess()
        self.assertFalse(list(Path(self.tmp.name).glob("sdf_axial_*.csv")))

    def test_validation(self):
        species = [("H2O", ("O1", "H1", "H2"), ("O", "H", "H"), [[0, 1, 2]])]
        coords = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
        for atoms in (("O1", "O1", "H2"), ("H", "H1", "H2")):
            with self.subTest(atoms=atoms), self.assertRaises(ValueError):
                self.make_analysis(coords, species, {0: ["H"]}, reference_atoms=atoms)
        with self.assertRaises(ValueError):
            SDFConfig(0, ("O1", "H1", "H2"), {0: ["H"]}, self_mode=True, relative_density=True)
        with self.assertRaises(ValueError):
            SDFConfig(0, ("O1", "H1"), {0: ["H"]}, cut_plane=True)
        with self.assertRaises(ValueError):
            self.make_analysis(coords, species, {0: ["H"]}, reference_atoms=("O1", "O1"))


if __name__ == "__main__":
    unittest.main()
