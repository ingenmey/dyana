import tempfile
import unittest
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np

from io_support.input_providers import FileInputProvider, NullInputProvider
from workflow.workflow_prompts import WorkflowPrompts


class WorkflowPromptsTests(unittest.TestCase):
    def test_setup_failure_closes_trajectory(self):
        fin = StringIO("not an XYZ frame")
        provider = FileInputProvider(lines=["10", "11", "12"], fallback=NullInputProvider())
        with patch("workflow.workflow_prompts.open", return_value=fin):
            with self.assertRaises(ValueError):
                WorkflowPrompts(provider).prepare_trajectory("invalid.xyz", "xyz")
        self.assertTrue(fin.closed)

    def test_save_and_reuse_reviewed_topology(self):
        frames = []
        for offset in (0, 0.1):
            atoms = [
                f"{symbol} {x + origin + offset} {y} 1"
                for origin in (1, 6)
                for symbol, x, y in (("O", 0, 1), ("H", 0.96, 1), ("H", -0.24, 1.93))
            ]
            frames.append("6\nwater\n" + "\n".join(atoms) + "\n")

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "water.xyz"
            path.write_text("".join(frames), encoding="utf-8")
            setup = Path(tmp) / "setup.json"
            provider = FileInputProvider(lines=[
                "10", "11", "12",   # Cell lengths.
                "n", "n", "1",    # Decline plot and topology, then choose bond edits.
                "1", "2", "",     # Break all bonds in the water type.
                "n", "y",         # Accept the rebuilt topology.
            ], fallback=NullInputProvider())
            workflow = WorkflowPrompts(provider)

            reviewed = workflow.prepare_trajectory(path, "xyz", save_prepared_setup_path=setup)
            with reviewed.fin:
                counts = {m.formula: reviewed.topology_frame.get_molecule_count(m) for m in reviewed.topology_registry}
                self.assertEqual(counts, {"O": 2, "H": 4})

            restored = workflow.prepare_trajectory_from_setup(path, setup)
            with restored.fin:
                self.assertEqual(
                    {m.formula: restored.topology_frame.get_molecule_count(m) for m in restored.topology_registry},
                    counts,
                )
                np.testing.assert_allclose(restored.box_size, [10, 11, 12])
                restored.read_frame()
                np.testing.assert_allclose(restored.coords[0], [1.1, 1, 1])
