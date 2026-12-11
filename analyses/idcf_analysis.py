from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import comb

import numpy as np
from scipy.spatial import cKDTree

from analyses.common.base_analysis import BaseAnalysis
from analyses.common.histogram import HistogramND
from io_support.console import console
from io_support.output_writer import selection_name, write_histogram_1d, write_table


@dataclass(frozen=True)
class IDCFCompoundSelection:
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
class IDCFConfig:
    proton_sites: list[IDCFCompoundSelection]
    acceptor_sites: list[IDCFCompoundSelection]
    acceptor_identity: str = "molecule"
    bond_cutoff: float | None = None
    use_continuous: bool = False
    apply_correction: bool = True
    corr_depth: int = 100
    frame_time_fs: float = 1.0
    write_lifetime_histogram: bool = False
    lifetime_max_ps: float | None = None
    lifetime_bin_count: int = 100
    lifetime_gap_ps: float = 0.0

    def __post_init__(self):
        object.__setattr__(self, "proton_sites", _normalize_sites("proton_sites", self.proton_sites))
        object.__setattr__(self, "acceptor_sites", _normalize_sites("acceptor_sites", self.acceptor_sites))
        if self.acceptor_identity not in {"molecule", "site"}:
            raise ValueError("acceptor_identity must be 'molecule' or 'site'.")
        if self.bond_cutoff is not None and self.bond_cutoff <= 0:
            raise ValueError("bond_cutoff must be > 0 when set.")
        if self.corr_depth < 1:
            raise ValueError("corr_depth must be >= 1.")
        if self.frame_time_fs <= 0:
            raise ValueError("frame_time_fs must be positive.")
        if self.lifetime_max_ps is not None and self.lifetime_max_ps <= 0:
            raise ValueError("lifetime_max_ps must be positive when set.")
        if self.lifetime_bin_count < 1:
            raise ValueError("lifetime_bin_count must be >= 1.")
        if self.lifetime_gap_ps < 0:
            raise ValueError("lifetime_gap_ps must be >= 0.")


def _normalize_sites(name: str, sites: list[IDCFCompoundSelection]) -> list[IDCFCompoundSelection]:
    if not sites:
        raise ValueError(f"{name} must not be empty.")
    indices = [site.compound_index for site in sites]
    if len(indices) != len(set(indices)):
        raise ValueError(f"{name} must not repeat the same compound index.")
    return list(sites)


def _interval_correlation(intervals, max_tau: int, continuous: bool) -> np.ndarray:
    correlation = np.zeros(max_tau, dtype=np.float64)
    for index, (start, end) in enumerate(intervals):
        length = end - start
        local_max = min(max_tau, length)
        correlation[:local_max] += length - np.arange(local_max)
        if continuous:
            continue

        for later_index in range(index + 1, len(intervals)):
            later_start, later_end = intervals[later_index]
            first_lag = later_start - end + 1
            if first_lag >= max_tau:
                break
            stop = min(max_tau, later_end - start)
            first_lag = max(0, first_lag)
            if first_lag >= stop:
                continue
            lags = np.arange(first_lag, stop)
            correlation[first_lag:stop] += (
                np.minimum(end, later_end - lags)
                - np.maximum(start, later_start - lags)
            )
    return correlation


class IDCFAnalysis(BaseAnalysis):
    """Identity autocorrelation of acceptor contexts."""

    def prompt_config(self, provider=None):
        provider = self.get_input_provider(provider)
        proton_sites = [
            IDCFCompoundSelection(
                index, self.atom_selection(role="proton", compound=compound, provider=provider)
            )
            for index, compound in self.compound_selection(
                role="proton",
                multi=True,
                prompt_text="Choose the compounds with transferable protons (comma-separated numbers): ",
                provider=provider,
            )
        ]
        acceptor_sites = [
            IDCFCompoundSelection(
                index, self.atom_selection(role="acceptor", compound=compound, provider=provider)
            )
            for index, compound in self.compound_selection(
                role="acceptor",
                multi=True,
                prompt_text="Choose the compounds that may accept protons (comma-separated numbers): ",
                provider=provider,
            )
        ]
        acceptor_identity = provider.ask_choice(
            "Track acceptor identities by molecule or by individual site?", ["molecule", "site"], "molecule"
        )

        bond_cutoff = provider.ask_float(
            "Maximum proton-acceptor bond distance (Angstrom; 0 disables the cutoff):",
            0.0,
            display_default="none",
            minval=0.0,
        ) or None

        use_continuous = provider.ask_bool("Use the continuous autocorrelation function?", False)
        apply_correction = False
        if not use_continuous:
            apply_correction = provider.ask_bool("Apply the equilibrium correction?", True)
        corr_depth = provider.ask_int("Enter the maximum correlation depth (frames): ", 100, minval=1)
        frame_time_fs = provider.ask_float(
            "Time between input trajectory frames (fs), before stride:", 1.0, minval=1e-12
        )
        write_lifetime_histogram = provider.ask_bool("Calculate an identity lifetime histogram?", False)
        lifetime_max_ps = None
        lifetime_bin_count = 100
        lifetime_gap_ps = 0.0
        if write_lifetime_histogram:
            lifetime_max_ps = provider.ask_float(
                "Maximum histogram lifetime (ps; 0 uses the correlation depth):",
                0.0,
                display_default="correlation depth",
                minval=0.0,
            ) or None
            lifetime_bin_count = provider.ask_int("Enter the number of histogram bins: ", 100, minval=1)
            lifetime_gap_ps = provider.ask_float(
                "Merge identity windows separated by at most this time (ps):",
                0.0,
                minval=0.0,
            )

        return IDCFConfig(
            proton_sites=proton_sites,
            acceptor_sites=acceptor_sites,
            acceptor_identity=acceptor_identity,
            bond_cutoff=bond_cutoff,
            use_continuous=use_continuous,
            apply_correction=apply_correction,
            corr_depth=corr_depth,
            frame_time_fs=frame_time_fs,
            write_lifetime_histogram=write_lifetime_histogram,
            lifetime_max_ps=lifetime_max_ps,
            lifetime_bin_count=lifetime_bin_count,
            lifetime_gap_ps=lifetime_gap_ps,
        )

    def setup(self):
        console.info(
            "IDCF assumes a static topology with transferable protons already separated during the initial topology setup."
        )
        console.info("Per-frame molecule recognition is disabled; only coordinates are updated during the frame loop.")
        super().setup()

    def configure(self, config: IDCFConfig):
        self.bind_config(config)
        self.allow_compound_update = False

        topology_frame = self.traj.topology_frame
        self.proton_specs = self._resolve_named_sites(self.proton_sites, topology_frame)
        self.acceptor_specs = self._resolve_named_sites(
            self.acceptor_sites,
            topology_frame,
        )
        self.rebuild_runtime_state()

        if self.proton_indices.size == 0:
            raise ValueError("No proton atoms matched the selected compounds and labels in the initial frame.")
        if self.acceptor_indices.size == 0:
            raise ValueError("No acceptor sites matched the selected compounds and labels in the initial frame.")

        self.open_intervals = {}
        self.identity_intervals = defaultdict(list)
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
        self.n_acceptors = int(np.unique(self.acceptor_context_ids).size)

    def process_frame(self):
        frame_number = self.processed_frames
        frame_entities = self._collect_frame_entities()
        active_entities = set(frame_entities)

        for entity, start in list(self.open_intervals.items()):
            if entity not in active_entities:
                self.identity_intervals[entity].append((start, frame_number))
                del self.open_intervals[entity]

        for entity in active_entities:
            if entity not in self.open_intervals:
                self.open_intervals[entity] = frame_number

    def _collect_frame_entities(self) -> list[tuple[int, tuple[int, ...]]]:
        if self.proton_indices.size == 0 or self.acceptor_indices.size == 0:
            return []

        tree = cKDTree(self.traj.coords[self.acceptor_indices], boxsize=self.traj.box_size)
        if self.bond_cutoff is None:
            _, nearest = tree.query(self.traj.coords[self.proton_indices], k=1)
            valid = np.ones(self.proton_indices.size, dtype=bool)
        else:
            distances, nearest = tree.query(
                self.traj.coords[self.proton_indices],
                k=1,
                distance_upper_bound=self.bond_cutoff,
            )
            valid = np.isfinite(distances) & (nearest < self.acceptor_indices.size)

        bound_protons = [[] for _ in range(self.n_acceptors)]
        for proton_id, is_valid in enumerate(valid):
            if not is_valid:
                continue
            context_id = int(self.acceptor_context_ids[int(nearest[proton_id])])
            bound_protons[context_id].append(proton_id)

        return [
            (context_id, tuple(proton_ids))
            for context_id, proton_ids in enumerate(bound_protons)
        ]

    def postprocess(self):
        total_frames = self.processed_frames
        if total_frames <= 0:
            console.warn("No frames were processed.")
            return

        for entity, start in self.open_intervals.items():
            self.identity_intervals[entity].append((start, total_frames))
        self.open_intervals.clear()

        if not self.identity_intervals:
            console.warn("No acceptor identities were observed.")
            return

        max_tau = min(self.corr_depth, total_frames)
        frame_time_ps = self.frame_time_fs * self.frame_stride / 1000.0
        available_origins = np.arange(total_frames, total_frames - max_tau, -1, dtype=np.float64)
        selection = selection_name(
            ("a", self.selection_entries({site.compound_index: site.labels for site in self.acceptor_sites})),
            ("p", self.selection_entries({site.compound_index: site.labels for site in self.proton_sites})),
        )

        state_numerators = defaultdict(lambda: np.zeros(max_tau, dtype=np.float64))
        intervals_by_state = defaultdict(list)
        for entity, intervals in self.identity_intervals.items():
            state = len(entity[1])
            contribution = _interval_correlation(intervals, max_tau, self.use_continuous)
            state_numerators[state] += contribution
            intervals_by_state[state].append(intervals)

        summary_numerator = sum(state_numerators.values(), np.zeros(max_tau, dtype=np.float64))
        summary_raw = summary_numerator / (self.n_acceptors * available_origins)
        proton_count = int(self.proton_indices.size)
        state_fractions = {
            state: state_numerators[state][0] / (self.n_acceptors * total_frames)
            for state in sorted(state_numerators)
        }
        state_raw = {
            state: state_numerators[state]
            / (self.n_acceptors * state_fractions[state] * available_origins)
            for state in state_fractions
        }

        console.info("IDCF state labels:")
        for state in sorted(intervals_by_state):
            description = f"acceptor context with {state} selected proton{'s' if state != 1 else ''} bound"
            if state == 0:
                description += " (unprotonated)"
            console.key_value(f"n{state}", description, indent=2)
        console.info(
            "Each state-resolved file correlates exact acceptor-plus-proton-set identities within that state."
        )

        console.key_value("Acceptor identity", self.acceptor_identity)
        raw_name = "idcf_con" if self.use_continuous else "idcf_int_raw"
        raw_header = "IDCF" if self.use_continuous else "IDCF_raw"
        self._write_correlation(raw_name, selection, raw_header, summary_raw, frame_time_ps)
        for state, values in state_raw.items():
            self._write_correlation(
                raw_name,
                f"n{state}_{selection}",
                raw_header,
                values,
                frame_time_ps,
            )

        if not self.use_continuous and self.apply_correction:
            summary_baseline = sum(
                fraction * fraction / comb(proton_count, state)
                for state, fraction in state_fractions.items()
            )
            console.key_value("Summarized equilibrium baseline", f"{summary_baseline:.8g}")
            if 1.0 - summary_baseline <= np.finfo(float).eps:
                console.warn("The summarized corrected IDCF is undefined because its equilibrium variance is zero.")
                summary_corrected = np.full(max_tau, np.nan)
            else:
                summary_corrected = (summary_raw - summary_baseline) / (1.0 - summary_baseline)
            self._write_correlation(
                "idcf_int_corr",
                selection,
                "IDCF_corrected",
                summary_corrected,
                frame_time_ps,
            )

            for state, raw in state_raw.items():
                combinations = comb(proton_count, state)
                baseline = state_fractions[state] / combinations
                console.key_value(
                    f"n{state} equilibrium baseline",
                    f"q={state_fractions[state]:.8g}, combinations={combinations}, B={baseline:.8g}",
                    indent=2,
                )
                if 1.0 - baseline <= np.finfo(float).eps:
                    console.warn(
                        f"The corrected IDCF for n={state} is undefined because its equilibrium variance is zero."
                    )
                    corrected = np.full(max_tau, np.nan)
                else:
                    corrected = (raw - baseline) / (1.0 - baseline)
                self._write_correlation(
                    "idcf_int_corr",
                    f"n{state}_{selection}",
                    "IDCF_corrected",
                    corrected,
                    frame_time_ps,
                )

        if self.write_lifetime_histogram:
            lifetime_max_ps = self.lifetime_max_ps or self.corr_depth * frame_time_ps
            lifetime_edges = np.linspace(0.0, lifetime_max_ps, self.lifetime_bin_count + 1)
            all_lifetimes = []
            for state in sorted(intervals_by_state):
                lifetimes = []
                for intervals in intervals_by_state[state]:
                    merged = []
                    for start, end in intervals:
                        if merged and (start - merged[-1][1]) * frame_time_ps <= self.lifetime_gap_ps + 1e-12:
                            merged[-1] = (merged[-1][0], end)
                        else:
                            merged.append((start, end))
                    lifetimes.extend(
                        (end - start) * frame_time_ps
                        for start, end in merged
                        if start > 0 and end < total_frames
                    )
                lifetimes_ps = np.asarray(lifetimes, dtype=np.float64)
                all_lifetimes.extend(lifetimes_ps)
                in_range = lifetimes_ps[lifetimes_ps <= lifetime_max_ps]
                overflow = int(lifetimes_ps.size - in_range.size)
                mean_ps = float(lifetimes_ps.mean()) if lifetimes_ps.size else np.nan
                lifetime_hist = HistogramND([lifetime_edges.copy()])
                if in_range.size:
                    lifetime_hist.add(in_range)
                lifetime_filename = write_histogram_1d(
                    f"idcf_hist_n{state}_{selection}.csv", lifetime_hist, headers=["lifetime/ps", "count"]
                )
                console.success(f"Saved IDCF lifetime histogram for state n={state} to {lifetime_filename.name}")
                mean_text = f"{mean_ps:.6g} ps" if lifetimes_ps.size else "n/a"
                console.key_value(
                    f"n{state} complete identity windows",
                    f"{lifetimes_ps.size}; mean={mean_text}; histogram overflow={overflow}",
                )

            all_lifetimes = np.asarray(all_lifetimes, dtype=np.float64)
            overall_mean = float(all_lifetimes.mean()) if all_lifetimes.size else np.nan
            overall_text = f"{overall_mean:.6g} ps" if all_lifetimes.size else "n/a"
            console.key_value("All complete identity windows", f"{all_lifetimes.size}; mean={overall_text}")

    @staticmethod
    def _write_correlation(name, selection, header, values, frame_time_ps):
        filename = write_table(
            f"{name}_{selection}.csv",
            headers=["tau/ps", header],
            data=((tau * frame_time_ps, value) for tau, value in enumerate(values)),
        )
        console.success(f"Saved IDCF results to {filename.name}")
