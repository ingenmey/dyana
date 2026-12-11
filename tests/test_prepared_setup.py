import unittest
from io import StringIO
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch

from core.trajectory_loader import BOND_DISTANCE_OVERRIDES, load_trajectory
from workflow.prepared_setup import (
    PreparedSetupValidationError,
    build_prepared_setup,
    load_prepared_setup,
    save_prepared_setup,
    validate_prepared_setup,
)


def water_trajectory(count):
    rows = [f"{3 * count}\nwater"]
    for i in range(count):
        x = 1 + 4 * i
        rows.extend([f"O {x} 1 1", f"H {x + 0.96} 1 1", f"H {x - 0.24} 1.93 1"])
    traj = load_trajectory(StringIO("\n".join(rows)), "xyz", [10, 10, 10])
    traj.read_frame()
    traj.rebuild_topology()
    return traj


class PreparedSetupTests(unittest.TestCase):
    def test_accepts_same_compound_types_with_different_counts(self):
        setup = build_prepared_setup(water_trajectory(1), "water.xyz", "xyz", [10, 10, 10])
        validate_prepared_setup(water_trajectory(2), setup)

    def test_rejects_different_compound_types(self):
        traj = water_trajectory(1)
        setup = build_prepared_setup(traj, "water.xyz", "xyz", [10, 10, 10])
        traj.forbidden_bonds.add((0, 1))
        traj.rebuild_topology()
        with self.assertRaises(PreparedSetupValidationError):
            validate_prepared_setup(traj, setup)

    def test_rejects_changed_canonical_labels(self):
        traj = water_trajectory(1)
        setup = build_prepared_setup(traj, "water.xyz", "xyz", [10, 10, 10])
        setup["compound_types"][0]["labels"][-1] = "H9"
        with self.assertRaises(PreparedSetupValidationError):
            validate_prepared_setup(traj, setup)

    def test_load_rejects_unsupported_version(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "setup.json"
            save_prepared_setup(path, {"format_version": 1})
            with self.assertRaisesRegex(PreparedSetupValidationError, "version"):
                load_prepared_setup(path)

    def test_load_rejects_changed_bond_distance_overrides(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "setup.json"
            setup = build_prepared_setup(water_trajectory(1), "water.xyz", "xyz", [10, 10, 10])
            save_prepared_setup(path, setup)
            with patch.dict(BOND_DISTANCE_OVERRIDES, {"H-O": 2.0}):
                with self.assertRaisesRegex(PreparedSetupValidationError, "bond_distance_overrides"):
                    load_prepared_setup(path)
