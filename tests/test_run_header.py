import io
import unittest
from pathlib import Path

from io_support.console import Console
from io_support.run_header import RunHeader, build_run_header, render_run_header


class RunHeaderTests(unittest.TestCase):
    def test_header_includes_run_context(self):
        paths = ["water.xyz", "results", "results/dyana.log", "results/input.log", "setup.json"]
        command = "dyana water.xyz -o results"
        header = build_run_header(
            paths[0], traj_format="xyz", output_dir=paths[1], console_log_path=paths[2],
            input_log_path=paths[3], prepared_setup=paths[4], command_line=command,
        )
        text = "\n".join(header.lines)
        for path in paths:
            self.assertIn(str(Path(path).resolve()), text)
        self.assertIn(command, text)

    def test_header_can_render_on_non_unicode_terminal(self):
        buffer = io.BytesIO()
        stream = io.TextIOWrapper(buffer, encoding="ascii")
        console = Console(stream=stream, log_path=None, use_color=False)
        render_run_header(console, RunHeader("dev", "Dyana dev", ["Command: dyana water.xyz"]))
        text = buffer.getvalue().decode("ascii")
        self.assertIn("Dyana", text)
        self.assertIn("dyana water.xyz", text)
