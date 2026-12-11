import io
import tempfile
import unittest
from pathlib import Path

from io_support.console import Console, strip_ansi


class ConsoleTests(unittest.TestCase):
    def test_log_mirrors_messages_without_ansi(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "logs" / "dyana.log"
            stream = io.StringIO()
            console = Console(stream=stream, log_path=path, use_color=True)
            console.warn("Something happened")
            console.close()

            text = stream.getvalue()
            self.assertNotEqual(strip_ansi(text), text)
            self.assertEqual(path.read_text(encoding="utf-8"), strip_ansi(text))

    def test_interactive_reply_is_logged_not_echoed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dyana.log"
            stream = io.StringIO()
            console = Console(stream=stream, log_path=path, use_color=False)
            console.prompt("Question?")
            console.log_reply("answer")
            console.close()

            self.assertNotIn("answer", stream.getvalue())
            self.assertEqual(path.read_text(encoding="utf-8").split(), ["Question?", "answer"])
