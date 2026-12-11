import io
import unittest

import numpy as np

from core.trajectory_loader import load_trajectory


class LammpsLoaderTests(unittest.TestCase):
    def test_preserves_atom_identity_and_wraps_coordinates(self):
        dump = """ITEM: TIMESTEP
0
ITEM: NUMBER OF ATOMS
2
ITEM: BOX BOUNDS pp pp pp
0 10
0 12
0 14
ITEM: ATOMS id element x y z
2 H 12.0 -1.0 15.0
1 O 1.0 0.0 0.0
"""
        traj = load_trajectory(io.StringIO(dump), "lammps", np.zeros(3))
        traj.read_frame()

        self.assertEqual(traj.symbols, ["O", "H"])
        np.testing.assert_allclose(traj.box_size, [10, 12, 14])
        np.testing.assert_allclose(traj.coords, [[1, 0, 0], [2, 11, 1]])

    def test_missing_coordinate_columns_raise_value_error(self):
        dump = """ITEM: TIMESTEP
0
ITEM: NUMBER OF ATOMS
1
ITEM: BOX BOUNDS pp pp pp
0 10
0 10
0 10
ITEM: ATOMS id element q
1 O -0.8
"""
        traj = load_trajectory(io.StringIO(dump), "lammps", np.zeros(3))

        with self.assertRaises(ValueError):
            traj.read_frame()


if __name__ == "__main__":
    unittest.main()
