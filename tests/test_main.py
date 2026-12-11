import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


MAIN = Path(__file__).resolve().parents[1] / "main.py"


class MainTests(unittest.TestCase):
    def test_default_cli_rejects_beta_choice_and_runs_density(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            trajectory = path / "oxygen.XYZ"
            trajectory.write_text("1\noxygen\nO 1 1 1\n", encoding="utf-8")
            answers = path / "answers.txt"
            answers.write_text(
                "10\n10\n10\nn\ny\nptnc\ndens\nz\n5\nn\nn\n1\n1\n1\n", encoding="utf-8"
            )
            output = path / "results"

            run = subprocess.run(
                [sys.executable, "-B", str(MAIN), str(trajectory), "-i", str(answers), "-o", str(output)],
                capture_output=True, text=True, timeout=30,
            )

            self.assertEqual(run.returncode, 0, run.stderr)
            table, = output.glob("*.csv")
            rows = table.read_text(encoding="utf-8").splitlines()[1:]
            self.assertEqual(sum(float(row.split(";")[1]) for row in rows), 1.0)

    def test_beta_cli_warns_when_selecting_event_conditioned_analysis(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            trajectory = path / "oxygen.xyz"
            trajectory.write_text("1\noxygen\nO 1 1 1\n", encoding="utf-8")
            run = subprocess.run(
                [sys.executable, "-B", str(MAIN), str(trajectory), "--beta", "-o", tmp],
                input="10\n10\n10\nn\ny\nptnc\n", capture_output=True, text=True, timeout=30,
            )

            self.assertIn("OH- + H2O", run.stdout)
            self.assertIn("Input interrupted", run.stderr)
