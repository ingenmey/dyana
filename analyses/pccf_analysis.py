from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

from analyses.common.base_analysis import BaseAnalysis
from io_support.console import console
from io_support.output_writer import selection_name, write_table


@dataclass(frozen=True)
class PCCFCompoundSelection:
    compound_index: int
    labels: list[str]

    def __post_init__(self):
        if self.compound_index < 0:
            raise ValueError("compound_index must be >= 0.")
        labels = [str(label) for label in self.labels]
        if not labels:
            raise ValueError("labels must not be empty.")
        object.__setattr__(self, "labels", labels)


@dataclass(frozen=True)
class PCCFConfig:
    proton_sites: list[PCCFCompoundSelection]
    acceptor_sites: list[PCCFCompoundSelection]
    acceptor_identity: str = "molecule"
    chain_mechanism: str = "acidic"
    bond_cutoff: float = 1.2
    dwell_threshold: int = 2
    max_unassigned_gap: int = 2
    max_chain_gaps: list[int] = field(default_factory=lambda: [100])
    write_transfer_events: bool = False

    def __post_init__(self):
        object.__setattr__(self, "proton_sites", _normalize_sites("proton_sites", self.proton_sites))
        object.__setattr__(self, "acceptor_sites", _normalize_sites("acceptor_sites", self.acceptor_sites))

        if self.acceptor_identity not in {"molecule", "site"}:
            raise ValueError("acceptor_identity must be 'molecule' or 'site'.")
        if self.chain_mechanism not in {"acidic", "alkaline"}:
            raise ValueError("chain_mechanism must be 'acidic' or 'alkaline'.")
        if self.bond_cutoff <= 0:
            raise ValueError("bond_cutoff must be > 0.")
        if self.dwell_threshold < 0:
            raise ValueError("dwell_threshold must be >= 0.")
        if self.max_unassigned_gap < 0:
            raise ValueError("max_unassigned_gap must be >= 0.")

        object.__setattr__(
            self,
            "max_chain_gaps",
            _normalize_nonnegative_ints("max_chain_gaps", self.max_chain_gaps),
        )


@dataclass(frozen=True)
class TransferEvent:
    frame: int
    proton_id: int
    proton_atom_id: int
    donor_context: int
    donor_atom_id: int
    acceptor_context: int
    acceptor_atom_id: int


def _normalize_sites(name: str, sites: list[PCCFCompoundSelection]) -> list[PCCFCompoundSelection]:
    if not sites:
        raise ValueError(f"{name} must not be empty.")
    indices = [site.compound_index for site in sites]
    if len(indices) != len(set(indices)):
        raise ValueError(f"{name} must not repeat the same compound index.")
    return list(sites)


def _normalize_nonnegative_ints(name: str, values) -> list[int]:
    normalized: list[int] = []
    seen: set[int] = set()
    for value in values:
        value = int(value)
        if value < 0:
            raise ValueError(f"{name} must contain only values >= 0.")
        if value not in seen:
            normalized.append(value)
            seen.add(value)
    if not normalized:
        raise ValueError(f"{name} must not be empty.")
    return normalized


class PCCFAnalysis(BaseAnalysis):
    """Proton coupling correlation / transfer-chain analysis."""

    def prompt_config(self, provider=None):
        provider = self.get_input_provider(provider)
        proton_sites = [
            PCCFCompoundSelection(
                compound_index=index,
                labels=self.atom_selection(role="proton", compound=compound, provider=provider),
            )
            for index, compound in self.compound_selection(
                role="proton",
                multi=True,
                prompt_text="Choose the compounds with transferable protons (comma-separated numbers): ",
                provider=provider,
            )
        ]
        acceptor_sites = [
            PCCFCompoundSelection(
                compound_index=index,
                labels=self.atom_selection(role="acceptor", compound=compound, provider=provider),
            )
            for index, compound in self.compound_selection(
                role="acceptor",
                multi=True,
                prompt_text="Choose the compounds that may accept protons (comma-separated numbers): ",
                provider=provider,
            )
        ]
        acceptor_identity = provider.ask_choice(
            "Track acceptor contexts by molecule or by individual site?",
            ["molecule", "site"],
            "molecule",
        )
        console.plain("Proton-transfer chain mechanism:")
        console.key_value("0", "Acidic: accepting species donates next", indent=2)
        console.key_value("1", "Alkaline: donating species accepts next", indent=2)
        chain_mechanism = ("acidic", "alkaline")[
            provider.ask_int("Choose the mechanism: ", 0, minval=0, maxval=1)
        ]
        bond_cutoff = provider.ask_float(
            "Enter maximum proton-acceptor bond distance (in Angstrom): ", 1.2, minval=1e-12
        )
        dwell_threshold = provider.ask_int(
            "Enter minimum dwell time on an acceptor (in assigned frames): ", 2, minval=0
        )
        max_unassigned_gap = provider.ask_int(
            "Enter the maximum number of unassigned frames to bridge between stable residences: ",
            2,
            minval=0,
        )

        while True:
            answer = provider.ask_str(
                "Enter one or more maximum chain gaps (in frames, comma-separated): ",
                default="100",
                display_default="100",
            )
            try:
                max_chain_gaps = _normalize_nonnegative_ints(
                    "max_chain_gaps", [int(value.strip()) for value in answer.split(",") if value.strip()]
                )
                break
            except ValueError:
                console.warn("Please enter one or more non-negative integers separated by commas.")

        return PCCFConfig(
            proton_sites=proton_sites,
            acceptor_sites=acceptor_sites,
            acceptor_identity=acceptor_identity,
            chain_mechanism=chain_mechanism,
            bond_cutoff=bond_cutoff,
            dwell_threshold=dwell_threshold,
            max_unassigned_gap=max_unassigned_gap,
            max_chain_gaps=max_chain_gaps,
            write_transfer_events=provider.ask_bool("Write accepted proton transfer events?", False),
        )

    def setup(self):
        console.info(
            "PCCF assumes a static topology with transferable protons already separated during the initial topology setup."
        )
        console.info("Per-frame molecule recognition is disabled; only coordinates are updated during the frame loop.")
        super().setup()

    def configure(self, config: PCCFConfig):
        self.bind_config(config)
        self.allow_compound_update = False
        self.required_residence_frames = max(self.dwell_threshold, 1)

        topology_frame = self.traj.topology_frame
        self.proton_specs = self._resolve_named_sites(self.proton_sites, topology_frame)
        self.acceptor_specs = self._resolve_named_sites(self.acceptor_sites, topology_frame)
        self.rebuild_runtime_state()

        if self.proton_indices.size == 0:
            raise ValueError("No proton atoms matched the selected compounds and labels in the initial frame.")
        if self.acceptor_indices.size == 0:
            raise ValueError("No acceptor sites matched the selected compounds and labels in the initial frame.")

        self.transfer_events: list[TransferEvent] = []
        self.confirmed_acceptors = np.full(self.proton_indices.size, -1, dtype=np.int32)
        self.confirmed_site_atoms = np.full(self.proton_indices.size, -1, dtype=np.int32)
        self.confirmed_gaps = np.zeros(self.proton_indices.size, dtype=np.int32)
        self.candidate_acceptors = np.full(self.proton_indices.size, -1, dtype=np.int32)
        self.candidate_site_atoms = np.full(self.proton_indices.size, -1, dtype=np.int32)
        self.candidate_starts = np.full(self.proton_indices.size, -1, dtype=np.int32)
        self.candidate_counts = np.zeros(self.proton_indices.size, dtype=np.int32)
        self.candidate_gaps = np.zeros(self.proton_indices.size, dtype=np.int32)
        self.mark_configured()

    def _resolve_named_sites(self, sites, topology_frame):
        compound_indices = sorted({site.compound_index for site in sites})
        resolved = {
            index: pair
            for index, pair in zip(compound_indices, self.resolve_compound_types(compound_indices))
        }

        runtime_specs = []
        for site in sites:
            compound_type, key = resolved[site.compound_index]
            local_indices = tuple(topology_frame.resolve_selection(compound_type, site.labels).local_indices)
            if not local_indices:
                raise ValueError(
                    f"No atoms matched labels {site.labels} in compound type {compound_type.formula}."
                )
            runtime_specs.append((key, local_indices))
        return tuple(runtime_specs)

    def rebuild_runtime_state(self):
        topology_frame = self.traj.topology_frame

        proton_parts = []
        for compound_key, local_indices in self.proton_specs:
            compound_type = topology_frame.get_compound_type_by_key(compound_key)
            atom_ids = topology_frame.get_atom_ids_for_local_indices(compound_type, local_indices)
            if atom_ids.size:
                proton_parts.append(atom_ids.astype(np.int32, copy=False))
        self.proton_indices = (
            np.concatenate(proton_parts) if proton_parts else np.empty(0, dtype=np.int32)
        )

        acceptor_parts = []
        context_parts = []
        next_context = 0
        for compound_key, local_indices in self.acceptor_specs:
            compound_type = topology_frame.get_compound_type_by_key(compound_key)
            molecule_atom_ids = topology_frame.get_molecule_atom_ids(compound_type)
            if len(molecule_atom_ids) == 0:
                continue

            atom_ids = molecule_atom_ids[:, list(local_indices)].reshape(-1).astype(np.int32, copy=False)
            acceptor_parts.append(atom_ids)
            if self.acceptor_identity == "molecule":
                context_parts.append(
                    np.repeat(
                        np.arange(next_context, next_context + len(molecule_atom_ids), dtype=np.int32),
                        len(local_indices),
                    )
                )
                next_context += len(molecule_atom_ids)
            else:
                context_parts.append(np.arange(next_context, next_context + atom_ids.size, dtype=np.int32))
                next_context += atom_ids.size

        self.acceptor_indices = (
            np.concatenate(acceptor_parts) if acceptor_parts else np.empty(0, dtype=np.int32)
        )
        self.acceptor_context_ids = (
            np.concatenate(context_parts) if context_parts else np.empty(0, dtype=np.int32)
        )
        self.n_protons = int(self.proton_indices.size)
        self.n_acceptors = int(np.unique(self.acceptor_context_ids).size)

    def process_frame(self):
        if self.proton_indices.size == 0 or self.acceptor_indices.size == 0:
            return

        tree = cKDTree(self.traj.coords[self.acceptor_indices], boxsize=self.traj.box_size)
        distances, nearest = tree.query(
            self.traj.coords[self.proton_indices],
            k=1,
            distance_upper_bound=self.bond_cutoff,
        )

        assignments = np.full(self.proton_indices.size, -1, dtype=np.int32)
        assignment_atoms = np.full(self.proton_indices.size, -1, dtype=np.int32)
        valid = np.isfinite(distances) & (nearest < self.acceptor_indices.size)
        nearest = np.asarray(nearest, dtype=np.intp)
        assignments[valid] = self.acceptor_context_ids[nearest[valid]]
        assignment_atoms[valid] = self.acceptor_indices[nearest[valid]]

        for proton_id, (assignment, atom_id) in enumerate(zip(assignments, assignment_atoms)):
            self._update_residence(proton_id, int(assignment), int(atom_id))

    def _update_residence(self, proton_id: int, assignment: int, assignment_atom_id: int):
        confirmed = int(self.confirmed_acceptors[proton_id])
        candidate = int(self.candidate_acceptors[proton_id])

        if candidate >= 0 and assignment == candidate:
            self.candidate_counts[proton_id] += 1
            self.candidate_gaps[proton_id] = 0
            if assignment_atom_id >= 0:
                self.candidate_site_atoms[proton_id] = assignment_atom_id
            if self.candidate_counts[proton_id] >= self.required_residence_frames:
                self._confirm_candidate(proton_id)
            return

        if assignment < 0:
            if candidate >= 0:
                self.candidate_gaps[proton_id] += 1
                if self.candidate_gaps[proton_id] > self.max_unassigned_gap:
                    self.confirmed_acceptors[proton_id] = -1
                    self.confirmed_site_atoms[proton_id] = -1
                    self.confirmed_gaps[proton_id] = 0
                    self._reset_candidate(proton_id)
                return
            if confirmed >= 0:
                self.confirmed_gaps[proton_id] += 1
                if self.confirmed_gaps[proton_id] > self.max_unassigned_gap:
                    self.confirmed_acceptors[proton_id] = -1
                    self.confirmed_site_atoms[proton_id] = -1
                    self.confirmed_gaps[proton_id] = 0
            return

        if assignment == confirmed:
            self.confirmed_gaps[proton_id] = 0
            self.confirmed_site_atoms[proton_id] = assignment_atom_id
            self._reset_candidate(proton_id)
            return

        self.candidate_acceptors[proton_id] = assignment
        self.candidate_site_atoms[proton_id] = assignment_atom_id
        self.candidate_starts[proton_id] = self.frame_idx
        self.candidate_counts[proton_id] = 1
        self.candidate_gaps[proton_id] = 0
        if self.required_residence_frames == 1:
            self._confirm_candidate(proton_id)

    def _confirm_candidate(self, proton_id: int):
        confirmed = int(self.confirmed_acceptors[proton_id])
        candidate = int(self.candidate_acceptors[proton_id])
        if confirmed >= 0 and confirmed != candidate:
            self.transfer_events.append(
                TransferEvent(
                    frame=int(self.candidate_starts[proton_id]),
                    proton_id=proton_id,
                    proton_atom_id=int(self.proton_indices[proton_id]),
                    donor_context=confirmed,
                    donor_atom_id=int(self.confirmed_site_atoms[proton_id]),
                    acceptor_context=candidate,
                    acceptor_atom_id=int(self.candidate_site_atoms[proton_id]),
                )
            )
        self.confirmed_acceptors[proton_id] = candidate
        self.confirmed_site_atoms[proton_id] = int(self.candidate_site_atoms[proton_id])
        self.confirmed_gaps[proton_id] = 0
        self._reset_candidate(proton_id)

    def _reset_candidate(self, proton_id: int):
        self.candidate_acceptors[proton_id] = -1
        self.candidate_site_atoms[proton_id] = -1
        self.candidate_starts[proton_id] = -1
        self.candidate_counts[proton_id] = 0
        self.candidate_gaps[proton_id] = 0

    def postprocess(self):
        if not self.transfer_events:
            console.warn("No confirmed proton transfer events were detected.")
            return

        console.key_value("Stable transfer events", len(self.transfer_events))
        console.key_value("Chain mechanism", self.chain_mechanism)
        console.key_value("Acceptor identity", self.acceptor_identity)

        selection = selection_name(
            ("a", self.selection_entries({site.compound_index: site.labels for site in self.acceptor_sites})),
            ("p", self.selection_entries({site.compound_index: site.labels for site in self.proton_sites})),
        )
        dwell = f"dt{self.dwell_threshold}"
        for gap in self.max_chain_gaps:
            chain_counts = _count_transfer_chains(
                self.transfer_events,
                max_chain_gap=gap,
                mechanism=self.chain_mechanism,
            )
            total_chains = int(sum(chain_counts.values()))
            if total_chains == 0:
                continue

            running = 0
            rows = []
            for length in range(max(chain_counts), 0, -1):
                count = int(chain_counts.get(length, 0))
                running += count
                if running == 0:
                    continue
                rows.append((length, count, count / total_chains, running / total_chains))
            rows.reverse()

            filename = write_table(f"pccf_{dwell}_gap{gap}_{selection}.csv", ["n", "count", "C(n)", "P(n)"], rows)
            console.success(f"Saved PCCF chain distribution for gap {gap} to {filename.name}")

        if self.write_transfer_events:
            rows = (
                (
                    event.frame + 1,
                    self._format_atom_identity(event.proton_atom_id),
                    self._format_context_identity(event.donor_atom_id),
                    self._format_atom_identity(event.donor_atom_id),
                    self._format_context_identity(event.acceptor_atom_id),
                    self._format_atom_identity(event.acceptor_atom_id),
                )
                for event in self.transfer_events
            )
            filename = write_table(
                f"pccf_transfers_{dwell}_{selection}.csv",
                headers=["frame", "proton", "donor", "donor_site", "acceptor", "acceptor_site"],
                data=rows,
            )
            console.success(f"Saved accepted proton transfers to {filename.name}")

    def _format_context_identity(self, atom_id: int) -> str:
        atom_type_id, molecule_index, local_index = self.traj.topology_frame.get_atom_location(atom_id)
        compound_type = self.traj.topology_registry.get_by_index(atom_type_id)
        if self.acceptor_identity == "site":
            return f"{compound_type.formula}[{molecule_index + 1}].{compound_type.canonical_labels[local_index]}"
        return f"{compound_type.formula}[{molecule_index + 1}]"

    def _format_atom_identity(self, atom_id: int) -> str:
        atom_type_id, molecule_index, local_index = self.traj.topology_frame.get_atom_location(atom_id)
        compound_type = self.traj.topology_registry.get_by_index(atom_type_id)
        return f"{compound_type.formula}[{molecule_index + 1}].{compound_type.canonical_labels[local_index]}"


def _count_transfer_chains(
    transfer_events: list[TransferEvent],
    max_chain_gap: int,
    mechanism: str,
) -> Counter:
    if mechanism not in {"acidic", "alkaline"}:
        raise ValueError("mechanism must be 'acidic' or 'alkaline'.")

    acidic = mechanism == "acidic"
    events = sorted(
        transfer_events,
        key=lambda event: (event.frame, event.proton_id, event.donor_context, event.acceptor_context),
    )
    successors = np.full(len(events), -1, dtype=np.int32)
    pending_by_context: dict[int, list[int]] = defaultdict(list)

    for index, event in enumerate(events):
        continuation_context = event.donor_context if acidic else event.acceptor_context
        pending = pending_by_context[continuation_context]
        while pending and event.frame - events[pending[0]].frame > max_chain_gap:
            pending.pop(0)

        if pending:
            if acidic:
                match_index = next(
                    (
                        position
                        for position in range(len(pending) - 1, -1, -1)
                        if events[pending[position]].proton_id == event.proton_id
                    ),
                    None,
                )
            else:
                match_index = None
            if match_index is None:
                parent_index = pending.pop(0)
            else:
                parent_index = pending.pop(match_index)
            successors[parent_index] = index

        pending_context = event.acceptor_context if acidic else event.donor_context
        pending_by_context[pending_context].append(index)

    chain_counts: Counter = Counter()

    for index, event in enumerate(events):
        visited = {event.donor_context if acidic else event.acceptor_context}
        current_index = index
        length = 1

        while True:
            next_index = int(successors[current_index])
            if next_index < 0:
                break
            next_event = events[next_index]
            next_context = next_event.acceptor_context if acidic else next_event.donor_context
            if next_context in visited:
                break
            current_event = events[current_index]
            visited.add(current_event.acceptor_context if acidic else current_event.donor_context)
            current_index = next_index
            length += 1

        chain_counts[length] += 1

    return chain_counts
