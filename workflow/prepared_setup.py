from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from core.trajectory_loader import BOND_DISTANCE_OVERRIDES, BOND_DISTANCE_SCALE, EXCLUDED_ELEMENTS, NEIGHBOR_SEARCH_SCALE

FORMAT_VERSION = 2


class PreparedSetupValidationError(RuntimeError):
    """Raised when a prepared setup does not match the current trajectory state."""


def build_prepared_setup(traj, traj_file: str | Path, traj_format: str, cell_vectors) -> dict:
    """Build a reusable prepared-setup payload from the current trajectory state."""
    observed_counts = Counter()
    for compound_type in traj.topology_registry:
        observed_counts[compound_type.formula] += traj.topology_frame.get_molecule_count(compound_type)

    return {
        "format_version": FORMAT_VERSION,
        "recipe": {
            "trajectory_format": traj_format,
            "cell_vectors": [float(x) for x in cell_vectors],
            **_bond_settings(),
            "forbidden_bonds": [list(pair) for pair in sorted(traj.forbidden_bonds)],
        },
        "compound_types": _compound_type_entries(traj),
        "metadata": {
            "source_file": str(traj_file),
            "observed_counts": dict(sorted(observed_counts.items())),
            "saved_at": datetime.now(timezone.utc).isoformat(),
        },
    }


def save_prepared_setup(path: str | Path, prepared_setup: dict):
    """Write a prepared setup JSON file."""
    with open(path, "w", encoding="utf-8") as fout:
        json.dump(prepared_setup, fout, indent=2)
        fout.write("\n")


def load_prepared_setup(path: str | Path) -> dict:
    """Load a prepared setup JSON file."""
    with open(path, "r", encoding="utf-8") as fin:
        setup = json.load(fin)
    version = setup.get("format_version")
    if version != FORMAT_VERSION:
        raise PreparedSetupValidationError(
            f"Unsupported prepared setup version {version!r}; regenerate it with --save-prepared-setup."
        )
    recipe = setup["recipe"]
    for key, current in _bond_settings().items():
        saved = recipe.get(key)
        if saved != current:
            raise PreparedSetupValidationError(
                f"Prepared setup {key} {saved!r} does not match current configuration {current!r}."
            )
    return setup


def validate_prepared_setup(traj, prepared_setup: dict):
    """Validate that reconstructed topology matches the prepared setup."""
    expected = {_compound_signature(entry): tuple(entry["labels"]) for entry in prepared_setup["compound_types"]}
    observed = {compound.key: compound.canonical_labels for compound in traj.topology_registry}

    expected_keys = set(expected)
    observed_keys = set(observed)
    if expected_keys != observed_keys:
        missing = sorted(expected_keys - observed_keys)
        extra = sorted(observed_keys - expected_keys)
        details = []
        if missing:
            details.append(f"missing expected compound types: {missing}")
        if extra:
            details.append(f"found unexpected compound types: {extra}")
        raise PreparedSetupValidationError("Prepared setup does not match reconstructed compound list: " + "; ".join(details))

    for signature in sorted(expected_keys):
        if expected[signature] != observed[signature]:
            raise PreparedSetupValidationError(
                f"Prepared setup labels for compound {signature[0]} do not match reconstructed labels: "
                f"expected {expected[signature]}, got {observed[signature]}"
            )


def _bond_settings():
    return {
        "excluded_elements": sorted(EXCLUDED_ELEMENTS),
        "neighbor_search_scale": float(NEIGHBOR_SEARCH_SCALE),
        "bond_distance_scale": float(BOND_DISTANCE_SCALE),
        "bond_distance_overrides": dict(BOND_DISTANCE_OVERRIDES),
    }


def _compound_type_entries(traj):
    entries = []
    for compound_type in traj.topology_registry:
        formula, bond_types, graph_hash = compound_type.key
        entries.append(
            {
                "formula": formula,
                "bond_types": [list(pair) for pair in bond_types],
                "graph_hash": graph_hash,
                "labels": list(compound_type.canonical_labels),
            }
        )
    entries.sort(key=_compound_signature)
    return entries


def _compound_signature(entry):
    return (
        entry["formula"],
        tuple(tuple(pair) for pair in entry["bond_types"]),
        entry["graph_hash"],
    )
