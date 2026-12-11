import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from io_support.input_providers import FileInputProvider, InteractiveInputProvider, NullInputProvider


class InputProviderTests(unittest.TestCase):
    def test_interactive_log_replays_answers_and_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "logs" / "input.log"
            provider = InteractiveInputProvider(log_path=path)
            with patch("builtins.input", side_effect=["", "42"]):
                self.assertEqual(provider.ask_str("Name?", default="fallback"), "fallback")
                self.assertEqual(provider.ask_int("Number?"), 42)
            provider.close()

            replay = FileInputProvider(path, fallback=NullInputProvider())
            self.assertEqual(replay.ask_str("Name?", default="new-default"), "new-default")
            self.assertEqual(replay.ask_int("Number?"), 42)

    def test_script_fallback_answers_are_replayable(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.log"
            provider = FileInputProvider(lines=["", "nonsense", "-1", "3"], log_path=path)
            with patch("builtins.input", side_effect=["filled blank", "after EOF"]):
                self.assertEqual(provider.ask_str("First?"), "filled blank")
                self.assertEqual(provider.ask_float("Positive?", minval=0), 3)
                self.assertEqual(provider.ask_str("Last?"), "after EOF")
            provider.close()

            replay = FileInputProvider(path, fallback=NullInputProvider())
            self.assertEqual(replay.ask_str("First?"), "filled blank")
            self.assertEqual(replay.ask_float("Positive?", minval=0), 3)
            self.assertEqual(replay.ask_str("Last?"), "after EOF")

    def test_null_provider_rejects_missing_required_input(self):
        with self.assertRaises(RuntimeError):
            NullInputProvider().ask_str("Required?")
