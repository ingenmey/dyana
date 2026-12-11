import io
import tempfile
import unittest
from pathlib import Path

import numpy as np

from analyses.psdf_analysis import PSDFAnalysis, PSDFConfig
from core.topology import CompoundType, CompoundTypeRegistry, TopologyFrame
from io_support.console import console
from io_support.input_providers import NullInputProvider
from io_support.output_writer import configure_output, restore_output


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


class PSDFTrajectory:
    def __init__(self, coords, species, box=20):
        self.coords = np.asarray(coords, dtype=float)
        self.box_size = np.full(3, box, dtype=float)
        self.topology_frame = topology_for(species, len(self.coords))

    def read_frame(self):
        raise ValueError("End of trajectory")


class PSDFAnalysisTests(unittest.TestCase):
    def setUp(self):
        state = console.capture_state()
        self.addCleanup(console.restore_state, state)
        console.configure(stream=io.StringIO(), log_path=None, use_color=False)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        previous = configure_output(self.tmp.name, force_overwrite=True)
        self.addCleanup(restore_output, previous)
        self.species = [
            ("HO", ("O1", "H1"), ("O", "H"), [[0, 1]]),
            ("K", ("K1",), ("K",), [[2]]),
        ]

    def make_analysis(self, coords, **options):
        analysis = PSDFAnalysis(PSDFTrajectory(coords, self.species), NullInputProvider())
        config = dict(
            ref_compound_index=0, reference_atoms=("O1", "H1"), observed_sites={1: ["K1"]},
            half_width=2, resolution=5, radial_correction=False, cone_correction=False,
        )
        config.update(options)
        analysis.configure(PSDFConfig(**config))
        return analysis

    def test_signed_grid_is_symmetric_and_normalized(self):
        analysis = self.make_analysis([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
        analysis.process_frame()
        analysis.postprocess()

        path, = Path(self.tmp.name).glob("psdf_*.csv")
        data = np.loadtxt(path, delimiter=";")
        field = data[:, 2].reshape(5, 5)
        self.assertEqual(data.shape, (25, 3))
        self.assertAlmostEqual(field.sum(), 1.0, places=5)
        np.testing.assert_allclose(field, field[:, ::-1])
        self.assertGreater(np.count_nonzero(field), 2)
        script_path, = Path(self.tmp.name).glob("plot_psdf_*.py")
        script = script_path.read_text(encoding="utf-8")
        compile(script, script_path.name, "exec")

    def test_corrections_remain_finite_on_axis_and_origin(self):
        analysis = self.make_analysis(
            [[0, 0, 0], [1, 0, 0], [0, 0, 0]],
            radial_correction=True, cone_correction=True,
        )
        analysis.process_frame()
        analysis.postprocess()

        path, = Path(self.tmp.name).glob("psdf_*.csv")
        probability = np.loadtxt(path, delimiter=";")[:, 2]
        self.assertTrue(np.isfinite(probability).all())
        self.assertAlmostEqual(probability.sum(), 1.0, places=5)

    def test_reference_selections_expand_to_distinct_atom_pairs(self):
        species = [
            ("H2O", ("O1", "H1", "H2"), ("O", "H", "H"), [[0, 1, 2]]),
            ("K", ("K1",), ("K",), [[3]]),
        ]
        coords = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 0, 1]]
        fields = {}
        for reference in (("O", "H"), ("O1", "H1"), ("O1", "H2")):
            analysis = PSDFAnalysis(PSDFTrajectory(coords, species), NullInputProvider())
            analysis.configure(PSDFConfig(
                0, reference, {1: ["K1"]}, half_width=2, resolution=5,
                radial_correction=False, cone_correction=False,
            ))
            analysis.process_frame()
            analysis.postprocess()
            path = Path(self.tmp.name, f"psdf_H2O_K_[{reference[0]}r_{reference[1]}r_K1o].csv")
            fields[reference] = np.loadtxt(path, delimiter=";")[:, 2]

        np.testing.assert_allclose(
            fields[("O", "H")],
            (fields[("O1", "H1")] + fields[("O1", "H2")]) / 2,
            atol=1e-6,
        )

    def test_midpoint_mirror_adds_reflected_weight(self):
        analysis = self.make_analysis(
            [[0, 0, 0], [1, 0, 0], [0, 1, 0]], mirror_mode="midpoint",
        )
        analysis.process_frame()
        analysis.postprocess()
        path, = Path(self.tmp.name).glob("psdf_*.csv")
        data = np.loadtxt(path, delimiter=";")
        nonzero_z = np.unique(data[data[:, 2] > 0, 1])
        np.testing.assert_allclose(nonzero_z, [0, .8, 1.6])

    def test_each_observed_group_gets_its_own_plot_script(self):
        species = [
            ("HO", ("O1", "H1"), ("O", "H"), [[0, 1]]),
            ("K", ("K1",), ("K",), [[2]]),
            ("C", ("C1",), ("C",), [[3]]),
        ]
        analysis = PSDFAnalysis(
            PSDFTrajectory([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], species),
            NullInputProvider(),
        )
        analysis.configure(PSDFConfig(
            0, ("O1", "H1"), {1: ["K1"], 2: ["C1"]}, half_width=2,
            resolution=5, radial_correction=False, cone_correction=False,
        ))
        analysis.process_frame()
        analysis.postprocess()

        data_files = sorted(path.name for path in Path(self.tmp.name).glob("psdf_*.csv"))
        scripts = sorted(Path(self.tmp.name).glob("plot_psdf_*.py"))
        self.assertEqual(len(data_files), 2)
        self.assertEqual(len(scripts), 2)
        embedded = [
            next(line.split(" = ", 1)[1].strip("'\"") for line in script.read_text(encoding="utf-8").splitlines()
                 if line.startswith("DATA_FILE = "))
            for script in scripts
        ]
        self.assertEqual(sorted(embedded), data_files)
        for script in scripts:
            compile(script.read_text(encoding="utf-8"), script.name, "exec")

    def test_validation(self):
        with self.assertRaises(ValueError):
            self.make_analysis([[0, 0, 0], [1, 0, 0], [0, 1, 0]], reference_atoms=("O1", "O1"))
        with self.assertRaises(ValueError):
            PSDFConfig(0, ("O1", "H1"), {1: ["K1"]}, mirror_mode="bond")


if __name__ == "__main__":
    unittest.main()
