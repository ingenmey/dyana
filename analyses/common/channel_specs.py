from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from analyses.common.reference_channels import AngleChannel, DistanceChannel
from io_support.console import console
from io_support.output_writer import atom_token, compound_tokens, selection_name


def channel_stem(axis, ref_type, obs_type, compounds):
    tokens = compound_tokens(compounds)
    ref, obs = tokens[ref_type.key], tokens[obs_type.key]
    if isinstance(axis, DistanceSpec):
        return "rdf_" + selection_name(("r", [(ref, axis.ref_labels)]), ("o", [(obs, axis.obs_labels)]))
    endpoints = [
        atom_token(getattr(axis, f"{end}_labels"), getattr(axis, f"{end}_source"))
        for end in ("ref_base", "ref_tip", "obs_base", "obs_tip")
    ]
    a, b, c, d = endpoints
    return f"adf_{ref}_{obs}_[{a}_{b}]-[{c}_{d}]"


@dataclass(frozen=True)
class DistanceSpec:
    """Shared configuration for one distance-valued channel."""

    obs_compound_index: int
    ref_labels: list[str]
    obs_labels: list[str]
    include_intramolecular: bool = False
    max_distance: float = 10.0
    bin_count: int = 1000

    def __post_init__(self):
        if self.obs_compound_index < 0:
            raise ValueError("obs_compound_index must be >= 0.")
        if not self.ref_labels:
            raise ValueError("ref_labels must not be empty.")
        if not self.obs_labels:
            raise ValueError("obs_labels must not be empty.")
        if self.max_distance <= 0:
            raise ValueError("max_distance must be positive.")
        if self.bin_count < 1:
            raise ValueError("bin_count must be >= 1.")


@dataclass(frozen=True)
class AngleSpec:
    """Shared configuration for one angle-valued channel."""

    obs_compound_index: int
    ref_base_source: str
    ref_tip_source: str
    ref_base_labels: list[str]
    ref_tip_labels: list[str]
    obs_base_source: str
    obs_tip_source: str
    obs_base_labels: list[str]
    obs_tip_labels: list[str]
    enforce_shared_atom: bool = False
    bin_count: int = 180
    v1_cutoff: float | None = None
    v2_cutoff: float | None = None

    def __post_init__(self):
        if self.obs_compound_index < 0:
            raise ValueError("obs_compound_index must be >= 0.")
        for field_name in ("ref_base_source", "ref_tip_source", "obs_base_source", "obs_tip_source"):
            if getattr(self, field_name) not in {"r", "o"}:
                raise ValueError(f"{field_name} must be 'r' or 'o'.")
        for field_name in ("ref_base_labels", "ref_tip_labels", "obs_base_labels", "obs_tip_labels"):
            if not getattr(self, field_name):
                raise ValueError(f"{field_name} must not be empty.")
        if self.bin_count < 1:
            raise ValueError("bin_count must be >= 1.")
        if self.v1_cutoff is not None and self.v1_cutoff < 0:
            raise ValueError("v1_cutoff must be >= 0 or None.")
        if self.v2_cutoff is not None and self.v2_cutoff < 0:
            raise ValueError("v2_cutoff must be >= 0 or None.")


def prompt_distance_spec(owner, ref_type, label, provider=None):
    """Prompt for one distance-valued channel."""
    provider = owner.get_input_provider(provider)
    obs_compound_index, obs_type = owner.compound_selection(
        role="observed",
        prompt_text=f"Choose the observed compound for {label} (number): ",
        provider=provider,
    )
    ref_labels = owner.atom_selection(
        role="reference",
        compound=ref_type,
        prompt_text=f"Which reference atom(s) define {label}? (comma-separated) ",
        provider=provider,
    )
    obs_labels = owner.atom_selection(
        role="observed",
        compound=obs_type,
        prompt_text=f"Which observed atom(s) define {label}? (comma-separated) ",
        provider=provider,
    )
    include_intramolecular = False
    if obs_type.key == ref_type.key:
        include_intramolecular = provider.ask_bool(f"Include intramolecular distances in {label}?", False)
    return DistanceSpec(
        obs_compound_index=obs_compound_index,
        ref_labels=ref_labels,
        obs_labels=obs_labels,
        include_intramolecular=include_intramolecular,
        max_distance=provider.ask_float(
            f"Enter the maximum distance for {label} (in Angstrom): ", 10.0, minval=0.1
        ),
        bin_count=provider.ask_int(f"Enter the number of bins for {label}: ", 1000, minval=1),
    )


def prompt_angle_spec(owner, ref_type, label, provider=None):
    """Prompt for one angle-valued channel."""
    provider = owner.get_input_provider(provider)
    obs_compound_index, obs_type = owner.compound_selection(
        role="observed",
        prompt_text=f"Choose the observed compound for {label} (number): ",
        provider=provider,
    )

    sources = {}
    for field, prompt, default in (
        ("ref_base_source", "Base atom of the first vector", "r"),
        ("ref_tip_source", "Tip atom of the first vector", "r"),
        ("obs_base_source", "Base atom of the second vector", "o"),
        ("obs_tip_source", "Tip atom of the second vector", "o"),
    ):
        sources[field] = provider.ask_choice(f"{prompt} for {label}?", ["r", "o"], default)

    labels = {}
    for field, prompt, source in (
        ("ref_base_labels", "Which atom(s) are at the base of the first vector", sources["ref_base_source"]),
        ("ref_tip_labels", "Which atom(s) are at the tip of the first vector", sources["ref_tip_source"]),
        ("obs_base_labels", "Which atom(s) are at the base of the second vector", sources["obs_base_source"]),
        ("obs_tip_labels", "Which atom(s) are at the tip of the second vector", sources["obs_tip_source"]),
    ):
        labels[field] = owner.atom_selection(
            compound=ref_type if source == "r" else obs_type,
            prompt_text=f"{prompt} for {label}? ",
            provider=provider,
        )

    enforce_shared_atom = False
    if sorted(labels["ref_tip_labels"]) == sorted(labels["obs_base_labels"]):
        enforce_shared_atom = provider.ask_bool(
            "Should the tip atom of the reference vector and the base atom of the observed vector be the same atom?",
            True,
        )

    bin_count = provider.ask_int(f"Enter the number of bins for {label}: ", 180, minval=1)
    cutoffs = []
    for vector_name in ("first", "second"):
        while True:
            answer = provider.ask_str(
                f"Enter maximum length for the {vector_name} vector of {label}: ",
                default="",
                display_default="None",
            ).strip()
            if not answer:
                cutoffs.append(None)
                break
            try:
                cutoff = float(answer)
            except ValueError:
                cutoff = -1.0
            if cutoff >= 0:
                cutoffs.append(cutoff)
                break
            console.warn("Please enter a non-negative number or leave blank.")

    return AngleSpec(
        obs_compound_index=obs_compound_index,
        **sources,
        **labels,
        enforce_shared_atom=enforce_shared_atom,
        bin_count=bin_count,
        v1_cutoff=cutoffs[0],
        v2_cutoff=cutoffs[1],
    )


def build_distance_channel(owner, ref_type, ref_key, spec: DistanceSpec, output_name="r/Angstrom"):
    """Resolve one shared distance spec into selections and a DistanceChannel."""
    topology_frame = owner.traj.topology_frame
    (obs_type, obs_key), = owner.resolve_compound_types([spec.obs_compound_index])
    ref_selection = topology_frame.resolve_selection(ref_type, spec.ref_labels)
    obs_selection = topology_frame.resolve_selection(obs_type, spec.obs_labels)
    if len(ref_selection.local_indices) == 0 or len(obs_selection.local_indices) == 0:
        raise ValueError("Distance-axis label selection matched no atoms in the initial frame.")

    channel = DistanceChannel(
        ref_key=ref_key,
        obs_key=obs_key,
        ref_local_indices=ref_selection.local_indices,
        obs_local_indices=obs_selection.local_indices,
        include_intramolecular=spec.include_intramolecular,
        max_distance=spec.max_distance,
        bin_edges=np.linspace(0.0, spec.max_distance, spec.bin_count + 1),
        output_name=output_name,
    )
    return obs_type, obs_key, ref_selection, obs_selection, channel


def build_angle_channel(owner, ref_type, ref_key, spec: AngleSpec, output_name="angle/deg"):
    """Resolve one shared angle spec into selections and an AngleChannel."""
    topology_frame = owner.traj.topology_frame
    (obs_type, obs_key), = owner.resolve_compound_types([spec.obs_compound_index])
    ref_base_selection = topology_frame.resolve_selection(
        ref_type if spec.ref_base_source == "r" else obs_type,
        spec.ref_base_labels,
    )
    ref_tip_selection = topology_frame.resolve_selection(
        ref_type if spec.ref_tip_source == "r" else obs_type,
        spec.ref_tip_labels,
    )
    obs_base_selection = topology_frame.resolve_selection(
        obs_type if spec.obs_base_source == "o" else ref_type,
        spec.obs_base_labels,
    )
    obs_tip_selection = topology_frame.resolve_selection(
        obs_type if spec.obs_tip_source == "o" else ref_type,
        spec.obs_tip_labels,
    )
    if any(
        len(selection.local_indices) == 0
        for selection in (ref_base_selection, ref_tip_selection, obs_base_selection, obs_tip_selection)
    ):
        raise ValueError("Angle-axis label selection matched no atoms in the initial frame.")

    channel = AngleChannel(
        ref_key=ref_key,
        obs_key=obs_key,
        ref_base_source=spec.ref_base_source,
        ref_tip_source=spec.ref_tip_source,
        obs_base_source=spec.obs_base_source,
        obs_tip_source=spec.obs_tip_source,
        ref_base_local_indices=ref_base_selection.local_indices,
        ref_tip_local_indices=ref_tip_selection.local_indices,
        obs_base_local_indices=obs_base_selection.local_indices,
        obs_tip_local_indices=obs_tip_selection.local_indices,
        bin_edges=np.linspace(0.0, 180.0, spec.bin_count + 1),
        output_name=output_name,
        enforce_shared_atom=spec.enforce_shared_atom,
        v1_cutoff=spec.v1_cutoff,
        v2_cutoff=spec.v2_cutoff,
    )
    return (
        obs_type,
        obs_key,
        ref_base_selection,
        ref_tip_selection,
        obs_base_selection,
        obs_tip_selection,
        channel,
    )
