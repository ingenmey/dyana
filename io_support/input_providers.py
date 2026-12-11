"""Input providers for interactive, scripted, and non-interactive prompt flows."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from pathlib import Path

from io_support.console import console, strip_ansi


class InputProvider(ABC):
    """Abstract prompt/input provider."""

    def __init__(self, log_path=None):
        self.log_file = None
        if log_path:
            self.set_log_file(log_path)

    def set_log_file(self, log_path):
        self.close()
        path = Path(log_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.log_file = open(path, "w", buffering=1, encoding="utf-8")

    def close(self):
        if self.log_file:
            self.log_file.close()
            self.log_file = None

    def _write_log(self, question, answer):
        if self.log_file:
            self.log_file.write(f"# {strip_ansi(question).strip()}\n{answer}\n")

    @abstractmethod
    def ask_str(self, question: str, default=None, display_default=None) -> str:
        """Ask for a string value."""

    def ask_int(self, question: str, default=None, display_default=None, minval=None, maxval=None) -> int:
        while True:
            answer = self.ask_str(
                question,
                default=str(default) if default is not None else None,
                display_default=display_default,
            )
            try:
                value = int(answer)
            except ValueError:
                console.warn("Please enter a valid integer.")
                continue

            if (minval is not None and value < minval) or (maxval is not None and value > maxval):
                console.warn(_range_error_message("integer", minval, maxval))
            else:
                return value

    def ask_float(self, question: str, default=None, display_default=None, minval=None, maxval=None) -> float:
        while True:
            answer = self.ask_str(
                question,
                default=str(default) if default is not None else None,
                display_default=display_default,
            )
            try:
                value = float(answer)
            except ValueError:
                console.warn("Please enter a valid number.")
                continue

            if (minval is not None and value < minval) or (maxval is not None and value > maxval):
                console.warn(_range_error_message("number", minval, maxval))
            else:
                return value

    def ask_bool(self, question: str, default=False) -> bool:
        display_default = "Yes" if default else "No"
        default_letter = "y" if default else "n"

        while True:
            answer = self.ask_str(question, default=default_letter, display_default=display_default).strip().lower()
            if answer in ["y", "yes"]:
                return True
            if answer in ["n", "no"]:
                return False
            console.warn("Please answer with 'y' or 'n'.")

    def ask_choice(self, question: str, choices, default=None) -> str:
        choices_str = "/".join(choices)
        choices_lower = [choice.lower() for choice in choices]

        while True:
            answer = self.ask_str(f"{question} ({choices_str})", default=default).strip().lower()
            if answer in choices_lower:
                return answer
            console.warn(f"Please choose one of {choices_str}.")


class InteractiveInputProvider(InputProvider):
    """Prompt through stdin/stdout."""

    def ask_str(self, question: str, default=None, display_default=None) -> str:
        question = _format_question(question, default, display_default)
        while True:
            try:
                console.prompt(question)
                answer = input().strip()
            except EOFError:
                console.log_reply("")
                raise SystemExit("\nInput interrupted. Exiting.")

            console.log_reply(answer)

            if answer or default is not None:
                self._write_log(question, answer)
                return answer if answer else default
            console.warn("Invalid input. Try again.")


class FileInputProvider(InputProvider):
    """Read prompt answers from a scripted input file, falling back to another provider."""

    def __init__(self, file_path=None, fallback: InputProvider | None = None, log_path=None, lines=None):
        if lines is None and file_path is not None:
            lines = Path(file_path).read_text(encoding="utf-8").splitlines()
        self.lines = deque(lines if lines is not None else ())
        self.fallback = fallback or InteractiveInputProvider()
        super().__init__(log_path)

    def ask_str(self, question: str, default=None, display_default=None) -> str:
        question = _format_question(question, default, display_default)
        while self.lines and self.lines[0].startswith("#"):
            self.lines.popleft()
        if self.lines:
            answer = self.lines.popleft().strip()
            console.plain(f"{question} {answer}")
            if answer or default is not None:
                self._write_log(question, answer)
                return answer if answer else default

        answer = self.fallback.ask_str(question, default=default, display_default="")
        self._write_log(question, "" if answer == default else answer)
        return answer


class NullInputProvider(InputProvider):
    """Provider for code paths that must not prompt."""

    def ask_str(self, question: str, default=None, display_default=None) -> str:
        if default is not None:
            return default
        raise RuntimeError(f"Input requested without a default: {question}")


def _format_question(question, default=None, display_default=None):
    if display_default is None:
        display_default = default
    if display_default is not None and display_default != "":
        return f"{question} [{display_default}]"
    return question


def _range_error_message(kind, minval=None, maxval=None):
    if minval is not None and maxval is not None:
        return f"Please enter a {kind} between {minval} and {maxval}."
    if minval is not None:
        return f"Please enter a {kind} >= {minval}."
    if maxval is not None:
        return f"Please enter a {kind} <= {maxval}."
    return f"Please enter a valid {kind}."
