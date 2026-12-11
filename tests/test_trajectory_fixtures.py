import unittest
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np

from core import trajectory_loader
from core.geometry import distance_squared
from core.trajectory_loader import load_trajectory


FIXTURES = Path(__file__).resolve().parent / "fixtures"
PAIRED_PEROXIDE = """8
paired peroxide
O 0.000 0.000 0.000
H -0.960 0.000 0.000
O 1.450 0.000 0.000
H 2.410 0.000 0.000
H 7.410 0.000 0.000
O 6.450 0.000 0.000
H 4.040 0.000 0.000
O 5.000 0.000 0.000
"""


def compound_counts(traj):
    frame = traj.topology_frame
    return {compound.formula: frame.get_molecule_count(compound) for compound in frame.get_compound_types()}


class TrajectoryFixtureTests(unittest.TestCase):
    def test_xyz_rejects_truncated_frame(self):
        traj = load_trajectory(StringIO("2\nwater\nO 1 1 1\n"), "xyz", [10] * 3)
        with self.assertRaises(ValueError):
            traj.read_frame()

    def test_water_topology_and_atom_selection(self):
        with (FIXTURES / "water128.xyz").open(encoding="utf-8") as fin:
            traj = load_trajectory(fin, "xyz", [15.67] * 3)
            traj.read_frame()
            traj.rebuild_topology()

        self.assertEqual(compound_counts(traj), {"H2O": 128})
        frame = traj.topology_frame
        water, = frame.get_compound_types()
        for label, element, count in [("O", "O", 128), ("H", "H", 256), ("H1", "H", 128), ("H10", "H", 0)]:
            with self.subTest(label=label):
                selection = frame.resolve_selection(water, label)
                ids = frame.get_atom_ids_for_local_indices(water, selection.local_indices)
                self.assertCountEqual([traj.symbols[i] for i in ids], [element] * count)

    def test_equivalent_peroxides_keep_their_oh_pairs(self):
        traj = load_trajectory(StringIO(PAIRED_PEROXIDE), "xyz", [20] * 3)
        traj.read_frame()
        traj.rebuild_topology()

        self.assertEqual(compound_counts(traj), {"H2O2": 2})
        frame = traj.topology_frame
        peroxide, = frame.get_compound_types()
        for pair in (("O1", "H1"), ("O2", "H2")):
            oxygen, hydrogen = (
                frame.get_atom_ids_for_local_indices(peroxide, frame.resolve_selection(peroxide, label).local_indices)
                for label in pair
            )
            lengths_sq = [distance_squared(traj.coords[o], traj.coords[h], traj.box_size) for o, h in zip(oxygen, hydrogen)]
            np.testing.assert_allclose(lengths_sq, [0.96 ** 2] * 2)

    def test_forbidden_bonds_atomize_koh_fixture(self):
        with (FIXTURES / "koh_h2o.xyz").open(encoding="utf-8") as fin:
            traj = load_trajectory(fin, "xyz", [22.7274] * 3)
            traj.read_frame()

        with patch.multiple(trajectory_loader, BOND_DISTANCE_SCALE=1.4, BOND_DISTANCE_OVERRIDES={}):
            traj.rebuild_topology()
            self.assertEqual(compound_counts(traj), {"H2O": 123, "H3O2": 27, "HO": 123, "K": 150})

            frame = traj.topology_frame
            traj.forbidden_bonds = {
                tuple(sorted((int(ids[a]), int(ids[b]))))
                for compound in frame.get_compound_types()
                for ids in frame.get_molecule_atom_ids(compound)
                for a, b in compound.local_bonds
            }
            traj.rebuild_topology()
            self.assertEqual(compound_counts(traj), {"H": 450, "K": 150, "O": 300})

    def test_pair_specific_cutoff_can_split_a_stretched_oh_pair(self):
        traj = load_trajectory(StringIO("2\nstretched OH\nO 1 1 1\nH 2.33 1 1\n"), "xyz", [20] * 3)
        traj.read_frame()
        with patch.multiple(trajectory_loader, BOND_DISTANCE_SCALE=1.4, BOND_DISTANCE_OVERRIDES={}):
            traj.rebuild_topology()
            self.assertEqual(compound_counts(traj), {"HO": 1})

            trajectory_loader.BOND_DISTANCE_OVERRIDES["H-O"] = 1.28
            traj.rebuild_topology()
            self.assertEqual(compound_counts(traj), {"H": 1, "O": 1})
