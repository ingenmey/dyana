from __future__ import annotations

import numbers
import re
from collections import Counter
from pathlib import Path

from io_support.console import console


_ATOM_LABEL = re.compile(r"([A-Za-z]+)(\d+)")
_OUTPUT_DIR = Path(".")
_FORCE_OVERWRITE = False
_CLAIMED = set()
_INPUTS = set()


def configure_output(output_dir=".", force_overwrite=False):
    global _OUTPUT_DIR, _FORCE_OVERWRITE, _CLAIMED, _INPUTS
    previous = (_OUTPUT_DIR, _FORCE_OVERWRITE, _CLAIMED, _INPUTS)
    _OUTPUT_DIR = Path(output_dir)
    _FORCE_OVERWRITE = force_overwrite
    _CLAIMED, _INPUTS = set(), set()
    return previous


def restore_output(previous):
    global _OUTPUT_DIR, _FORCE_OVERWRITE, _CLAIMED, _INPUTS
    _OUTPUT_DIR, _FORCE_OVERWRITE, _CLAIMED, _INPUTS = previous


def protect_inputs(*paths):
    for path in paths:
        if path is not None:
            path = Path(path).resolve()
            if path in _CLAIMED:
                raise ValueError(f"Input conflicts with a run output: {path}")
            _INPUTS.add(path)


def compound_tokens(compounds):
    compounds = tuple(compounds)
    counts = Counter(compound.formula for compound in compounds)
    return {
        compound.key: (f"{compound.formula}.c{index}" if counts[compound.formula] > 1 else compound.formula)
        for index, compound in enumerate(compounds, 1)
    }


def atom_token(labels, role):
    parts = []
    i = 0
    while i < len(labels):
        label = labels[i]
        match = _ATOM_LABEL.fullmatch(label)
        j = i + 1
        if match:
            element, start = match.groups()
            while j < len(labels) and labels[j] == f"{element}{int(start) + j - i}":
                j += 1
        parts.append(f"{label}-{int(start) + j - i - 1}" if j > i + 1 else label)
        i = j
    return "".join(parts) + role


def selection_name(*roles):
    """Format (role, [(compound, labels), ...]) entries in filename order."""
    compounds, atoms = [], []
    for role, entries in roles:
        entries = list(entries)
        compounds.append("+".join(compound for compound, _ in entries))
        atoms.append("+".join(
            atom_token(labels, f"{role}{index}" if len(entries) > 1 else role)
            for index, (_, labels) in enumerate(entries, 1)
        ))
    return "_".join(compounds) + "_[" + "_".join(atoms) + "]"


def resolve_output_path(filename, *, prefix="", tail="", companions=(), reserved=(), explicit=False,
                        rotate=True):
    """Claim a generated path and optional sibling names, then rotate existing outputs."""
    path = Path(filename)
    if not explicit and not path.is_absolute():
        path = _OUTPUT_DIR / path
    stem, suffix = path.stem, path.suffix
    patterns = (prefix + "{}" + tail + suffix, *companions, *reserved)
    budget = 251 - max(len(pattern) - 2 for pattern in patterns)  # Leave room for #99#.
    n = 1
    while True:
        number = "" if n == 1 else f"_{n}"
        shortened = not explicit and len(stem) + len(number) > budget
        candidate = stem
        if shortened:
            # Cut at a selection boundary and reserve room for closing a bracket.
            excerpt = stem[:budget - len(number) - len("_short]")]
            cut = max(excerpt.rfind(char) for char in "_+[")
            candidate = (excerpt[:cut] if cut > 0 else excerpt).rstrip("_+")
            if candidate.count("[") > candidate.count("]"):
                candidate += "]"
            candidate += "_short"
        paths = [path.with_name(pattern.format(candidate + number)) for pattern in patterns]
        keys = {p.resolve() for p in paths}
        if keys & _INPUTS:
            raise ValueError(f"Output conflicts with an active input: {next(iter(keys & _INPUTS))}")
        if not keys & _CLAIMED:
            break
        if explicit:
            raise ValueError(f"Output path already used in this run: {path}")
        n += 1

    path.parent.mkdir(parents=True, exist_ok=True)
    for target in paths[:1 + len(companions)]:
        if target.is_dir():
            raise IsADirectoryError(target)
        if rotate and target.exists() and not _FORCE_OVERWRITE:
            _rotate_existing_output(target)
    _CLAIMED.update(keys)
    if shortened or n > 1:
        console.info(f"Output name: {prefix}{stem}{tail}{suffix} -> {paths[0].name}")
    return paths[0]


def _rotate_existing_output(path):
    index = 1
    backups = []
    while True:
        name = f"#{index}#{path.name}"
        if len(name) > 255:
            raise ValueError(f"Backup name too long for {path}; use a fresh output directory.")
        backup = path.with_name(name)
        if backup.resolve() in _INPUTS or backup.resolve() in _CLAIMED or backup.is_dir():
            raise ValueError(f"Backup path conflicts with another file: {backup}")
        backups.append(backup)
        if not backup.exists():
            break
        index += 1
    for src, dst in reversed(list(zip([path, *backups], backups))):
        src.replace(dst)
    console.warn(f"Moved previous {path.name} to {backups[0].name}.")


def write_histogram_1d(filename, hist, headers=None, fields=None):
    if len(hist.bin_edges) != 1:
        raise ValueError("write_histogram_1d only supports one-dimensional histograms.")
    edges = hist.bin_edges[0]
    fields = list(hist.data) if fields is None else fields
    columns = [(edges[1:] + edges[:-1]) / 2, *(hist.data[field].ravel() for field in fields)]
    return write_table(filename, headers or ["bin_0", *fields], zip(*columns))


def write_table(filename, headers, data, *, prepared=False):
    """Stream a comment-header, semicolon-separated table."""
    path = Path(filename) if prepared else resolve_output_path(filename)
    with path.open("w", encoding="utf-8", newline="") as stream:
        stream.write("# " + ";  ".join(map(_format_field, headers)) + "\n")
        for row in data:
            fields = list(map(_format_field, row))
            if len(fields) != len(headers):
                raise ValueError(f"All rows must have {len(headers)} values, got {len(fields)}.")
            stream.write(" " + ";  ".join(fields) + "\n")
    return path


def _format_field(value):
    if isinstance(value, numbers.Integral):
        return str(int(value))
    if isinstance(value, numbers.Real):
        return f"{float(value):#.10g}"
    value = str(value)
    if any(char in value for char in ';"\r\n') or value != value.strip():
        return '"' + value.replace('"', '""') + '"'
    return value
