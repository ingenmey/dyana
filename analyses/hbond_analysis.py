from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.optimize import nnls
from scipy.spatial import cKDTree

from analyses.common.base_analysis import BaseAnalysis
from core.geometry import minimum_image
from io_support.console import console
from io_support.output_writer import selection_name, write_table


@dataclass(frozen=True)
class HBondConfig:
    """Atom selections and geometry for reactive hydrogen-bond dynamics."""

    donor_sites: dict[int, list[str]]
    acceptor_sites: dict[int, list[str]]
    proton_sites: dict[int, list[str]]
    bond_identity: str = "bridge"
    assignment_cutoff: float | None = None
    distance_cutoff: float = 3.5
    hydrogen_cutoff: float = 2.45
    angle_cutoff: float = 30.0
    distance_break: float | None = None
    hydrogen_break: float | None = None
    angle_break: float | None = None
    corr_depth: int = 100
    frame_time_fs: float = 1.0
    fit_start_ps: float = 0.0
    fit_end_ps: float | None = None

    def __post_init__(self):
        for role in ("donor", "acceptor", "proton"):
            sites = getattr(self, f"{role}_sites")
            if not sites or any(index < 0 or not labels for index, labels in sites.items()):
                raise ValueError(f"{role}_sites requires nonnegative compound indices and nonempty labels.")
        if self.bond_identity not in {"bridge", "directed"}:
            raise ValueError("bond_identity must be 'bridge' or 'directed'.")
        for name in ("assignment_cutoff", "distance_cutoff", "hydrogen_cutoff", "frame_time_fs"):
            value = getattr(self, name)
            if value is not None and (not np.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be finite and positive.")
        if not 0 < self.angle_cutoff <= 180:
            raise ValueError("angle_cutoff must be in (0, 180].")
        for name in ("distance", "hydrogen", "angle"):
            formation = getattr(self, f"{name}_cutoff")
            breaking = getattr(self, f"{name}_break")
            if breaking is not None and (not np.isfinite(breaking) or breaking < formation):
                raise ValueError(f"{name}_break must be finite and >= {name}_cutoff.")
        if self.angle_break is not None and self.angle_break > 180:
            raise ValueError("angle_break must be <= 180.")
        if self.corr_depth < 1:
            raise ValueError("corr_depth must be >= 1.")
        if not np.isfinite(self.fit_start_ps) or self.fit_start_ps < 0:
            raise ValueError("fit_start_ps must be finite and >= 0.")
        if self.fit_end_ps is not None and (
            not np.isfinite(self.fit_end_ps) or self.fit_end_ps <= self.fit_start_ps
        ):
            raise ValueError("fit_end_ps must be finite and > fit_start_ps.")


def _correlate(bond_intervals, neighbor_intervals, total_frames, depth):
    """Sum binary bond/neighbor correlations before lag and occupancy normalization."""
    by_pair = defaultdict(list)
    for (donor, proton, acceptor), intervals in bond_intervals.items():
        by_pair[tuple(sorted((donor, acceptor)))].append(intervals)
    size = next_fast_len(2 * total_frames - 1)
    auto = np.zeros(size // 2 + 1, dtype=np.float64)
    cross = np.zeros(size // 2 + 1, dtype=np.complex128)
    occupancy = np.zeros(total_frames)
    for pair, histories in by_pair.items():
        occupancy.fill(0)
        for start, end in neighbor_intervals[pair]:
            occupancy[start:end] = 1
        neighbor_fft = rfft(occupancy, n=size)
        for intervals in histories:
            occupancy.fill(0)
            for start, end in intervals:
                occupancy[start:end] = 1
            bond_fft = rfft(occupancy, n=size)
            auto += np.abs(bond_fft) ** 2
            cross += np.conj(bond_fft) * neighbor_fft
    # These FFT results count binary origin/endpoint pairs, so remove roundoff.
    bonded = np.rint(irfft(auto, n=size)[:depth])
    nearby = np.rint(irfft(cross, n=size)[:depth])
    normalization = (total_frames - np.arange(depth)) * (bonded[0] / total_frames)
    return bonded / normalization, (nearby - bonded) / normalization


class HBondAnalysis(BaseAnalysis):
    """Hydrogen-resolved bond dynamics with per-frame proton ownership."""

    def prompt_config(self, provider=None):
        provider = self.get_input_provider(provider)
        values = {}
        console.info("Selections follow the same atoms even when their protonation changes.")
        for role, description in (
            ("donor", "potential hydrogen-bond donor atoms"),
            ("acceptor", "potential hydrogen-bond acceptor atoms"),
            ("proton", "participating hydrogen atoms"),
        ):
            sites = {}
            for index, compound in self.compound_selection(
                role=role, multi=True, provider=provider,
                prompt_text=f"Choose compounds containing {description} (comma-separated numbers): ",
            ):
                sites[index] = self.atom_selection(
                    compound=compound, provider=provider,
                    prompt_text=f"Which atom(s) in compound {{compound_num}} ({{compound_name}}) are {description}? ",
                )
            values[f"{role}_sites"] = sites
        console.info("bridge keeps the same hydrogen and heavy-atom pair across donor reversal; directed splits it.")
        values["bond_identity"] = provider.ask_choice("Bond identity:", ["bridge", "directed"], "bridge")
        if provider.ask_bool("Limit nearest-site proton assignment by distance?", False):
            values["assignment_cutoff"] = provider.ask_float("Maximum assignment distance (Angstrom):", 1.2, minval=1e-12)
        for name, label, default, maximum in (
            ("distance", "Donor-acceptor distance (Angstrom)", 3.5, None),
            ("hydrogen", "Hydrogen distance to both endpoints (Angstrom)", 2.45, None),
            ("angle", "Angle at the nearer heavy atom (degrees)", 30.0, 180.0),
        ):
            values[f"{name}_cutoff"] = provider.ask_float(f"{label}, formation limit:", default, minval=1e-12, maxval=maximum)
        if provider.ask_bool("Use separate breaking thresholds (hysteresis)?", False):
            for name, unit in (("distance", "Angstrom"), ("hydrogen", "Angstrom"), ("angle", "degrees")):
                formation = values[f"{name}_cutoff"]
                values[f"{name}_break"] = provider.ask_float(
                    f"Breaking {name} limit ({unit}):", formation, minval=formation,
                    maxval=180.0 if name == "angle" else None,
                )
        values["corr_depth"] = provider.ask_int("Number of correlation lag points (sampled frames, including zero):", 100, minval=1)
        values["frame_time_fs"] = provider.ask_float("Time between input trajectory frames (fs), before stride:", 1.0, minval=1e-12)
        values["fit_start_ps"] = provider.ask_float("Kinetic fit start time (ps):", 0.0, minval=0.0)
        if provider.ask_bool("Limit the kinetic fit end time?", False):
            values["fit_end_ps"] = provider.ask_float("Kinetic fit end time (ps):", minval=values["fit_start_ps"])
        return HBondConfig(**values)

    def configure(self, config: HBondConfig):
        self.bind_config(config)
        self.allow_compound_update = False
        topology = self.traj.topology_frame
        for role in ("donor", "acceptor", "proton"):
            parts = []
            for index, labels in getattr(self, f"{role}_sites").items():
                (compound, _), = self.resolve_compound_types([index])
                selection = topology.resolve_selection(compound, labels)
                ids = topology.get_atom_ids_for_local_indices(compound, selection.local_indices)
                if ids.size == 0:
                    raise ValueError(f"No {role} atoms matched {labels} in {compound.formula}.")
                if any((compound.local_elements[i] == "H") != (role == "proton") for i in selection.local_indices):
                    raise ValueError("Select hydrogens as protons and non-hydrogen atoms as donors/acceptors.")
                parts.append(ids)
            setattr(self, f"{role}_indices", np.unique(np.concatenate(parts)))
        self.host_indices = np.union1d(self.donor_indices, self.acceptor_indices)
        self.is_donor = np.isin(self.host_indices, self.donor_indices)
        self.is_acceptor = np.isin(self.host_indices, self.acceptor_indices)
        for name in ("distance", "hydrogen", "angle"):
            if getattr(self, f"{name}_break") is None:
                setattr(self, f"{name}_break", getattr(self, f"{name}_cutoff"))
        self.open_neighbors = {}
        self.neighbor_intervals = defaultdict(list)
        self.open_bonds = {}
        self.bond_intervals = defaultdict(list)
        console.key_value("Bond identity", self.bond_identity)
        console.info("Proton ownership is reassigned each frame; compound membership is kept fixed.")
        self.mark_configured()

    def process_frame(self):
        coords, box = self.traj.coords, self.traj.box_size
        host_coords = coords[self.host_indices]
        tree = cKDTree(host_coords, boxsize=box)
        distances, owners = tree.query(
            coords[self.proton_indices], k=1,
            distance_upper_bound=self.assignment_cutoff if self.assignment_cutoff is not None else np.inf,
        )
        bound = defaultdict(list)
        for proton, owner, distance in zip(self.proton_indices, owners, distances):
            if np.isfinite(distance) and self.is_donor[owner]:
                bound[int(owner)].append(int(proton))

        pairs = tree.query_pairs(self.distance_break, output_type="ndarray")
        a, b = pairs.T
        eligible = (self.is_donor[a] & self.is_acceptor[b]) | (self.is_donor[b] & self.is_acceptor[a])
        pairs = pairs[eligible]
        pair_ids = self.host_indices[pairs]
        pair_keys = list(map(tuple, pair_ids))
        previous = np.fromiter((key in self.open_neighbors for key in pair_keys), dtype=bool, count=len(pair_keys))
        separation = np.linalg.norm(minimum_image(coords[pair_ids[:, 1]] - coords[pair_ids[:, 0]], box), axis=1)
        nearby = (separation > 0) & (separation < np.where(previous, self.distance_break, self.distance_cutoff))
        active_neighbors = {key for key, valid in zip(pair_keys, nearby) if valid}

        triples = []
        for first, second in pairs[nearby]:
            for donor, acceptor in ((first, second), (second, first)):
                if self.is_acceptor[acceptor]:
                    triples.extend((self.host_indices[donor], h, self.host_indices[acceptor]) for h in bound.get(donor, ()))
        active_bonds = set()
        if triples:
            triples = np.asarray(triples, dtype=np.intp)
            donor, proton, acceptor = triples.T
            da = np.linalg.norm(minimum_image(coords[acceptor] - coords[donor], box), axis=1)
            dh = np.linalg.norm(minimum_image(coords[proton] - coords[donor], box), axis=1)
            ah = np.linalg.norm(minimum_image(coords[proton] - coords[acceptor], box), axis=1)
            near_h, far_h = np.minimum(dh, ah), np.maximum(dh, ah)
            cosine = np.full(len(triples), -np.inf)
            np.divide(da**2 + near_h**2 - far_h**2, 2 * da * near_h, out=cosine, where=near_h > 0)
            if self.bond_identity == "bridge":
                triples[:, 0], triples[:, 2] = np.minimum(donor, acceptor), np.maximum(donor, acceptor)
            keys = list(map(tuple, triples))
            previous = np.fromiter((key in self.open_bonds for key in keys), dtype=bool, count=len(keys))
            h_limit = np.where(previous, self.hydrogen_break, self.hydrogen_cutoff)
            angle_limit = np.where(previous, self.angle_break, self.angle_cutoff)
            bonded = (far_h < h_limit) & (cosine > np.cos(np.deg2rad(angle_limit)))
            active_bonds = {key for key, valid in zip(keys, bonded) if valid}

        for active, opened, intervals in (
            (active_neighbors, self.open_neighbors, self.neighbor_intervals),
            (active_bonds, self.open_bonds, self.bond_intervals),
        ):
            for key in opened.keys() - active:
                intervals[key].append((opened.pop(key), self.processed_frames))
            for key in active - opened.keys():
                opened[key] = self.processed_frames

    def postprocess(self):
        total = self.processed_frames
        if total == 0:
            console.warn("No frames were processed.")
            return
        for opened, intervals in (
            (self.open_neighbors, self.neighbor_intervals), (self.open_bonds, self.bond_intervals),
        ):
            for key, start in opened.items():
                intervals[key].append((start, total))
            opened.clear()
        if not self.bond_intervals:
            console.warn("No hydrogen bonds were observed.")
            return

        depth = min(self.corr_depth, total)
        c, n = _correlate(self.bond_intervals, self.neighbor_intervals, total, depth)
        dt = self.frame_time_fs * self.frame_stride / 1000.0
        times = np.arange(depth) * dt
        selection = selection_name(
            ("d", self.selection_entries(self.donor_sites)),
            ("a", self.selection_entries(self.acceptor_sites)),
            ("p", self.selection_entries(self.proton_sites)),
        )
        filename = write_table(f"hbond_{selection}.csv", headers=["tau/ps", "c(t)", "n(t)"], data=zip(times, c, n))
        console.success(f"Saved hydrogen-bond correlations to {filename.name}")

        loss = -np.diff(c) / dt
        design = np.column_stack((c[:-1], -n[:-1]))
        fit = times[:-1] >= self.fit_start_ps
        if self.fit_end_ps is not None:
            fit &= times[:-1] <= self.fit_end_ps
        if np.count_nonzero(fit) < 2 or np.linalg.matrix_rank(design[fit]) < 2:
            console.warn("Kinetic fit unavailable: need at least two independent fit points.")
            return
        rates, residual = nnls(design[fit], loss[fit])
        for name, rate in zip(("f", "b"), rates):
            console.key_value(f"k_{name} (1/ps)", f"{rate:.6g}")
            console.key_value(f"tau_{name} (ps)", f"{1 / rate:.6g}" if rate > 0 else "inf")
        console.key_value("Fit RMS residual (1/ps)", f"{residual / np.sqrt(np.count_nonzero(fit)):.6g}")
        filename = write_table(
            f"hbond_fit_{selection}.csv", headers=["tau/ps", "-dc/dt/(1/ps)", "model/(1/ps)", "in_fit"],
            data=zip(times[:-1], loss, design @ rates, fit.astype(int)),
        )
        console.success(f"Saved hydrogen-bond fit diagnostics to {filename.name}")
