from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

from analyses.common.base_analysis import BaseAnalysis
from core.geometry import minimum_image
from io_support.console import console
from io_support.output_writer import selection_name, write_table


@dataclass(frozen=True)
class PercolationCompoundSelection:
    compound_index: int
    acceptor_labels: list[str]
    proton_labels: list[str]

    def __post_init__(self):
        if self.compound_index < 0:
            raise ValueError("compound_index must be >= 0.")
        acceptor_labels = [str(label) for label in self.acceptor_labels]
        proton_labels = [str(label) for label in self.proton_labels]
        if not acceptor_labels and not proton_labels:
            raise ValueError("Each included compound must define acceptors, donor protons, or both.")
        object.__setattr__(self, "acceptor_labels", acceptor_labels)
        object.__setattr__(self, "proton_labels", proton_labels)


@dataclass(frozen=True)
class PercolationConfig:
    compounds: list[PercolationCompoundSelection]
    restrict_seeds: bool = False
    seed_compound_indices: list[int] = field(default_factory=list)
    cutoff: float = 2.5
    max_depth: int = 5
    direction: int = 0
    fit_min_depth: int = 2
    fit_max_depth: int = -1

    def __post_init__(self):
        object.__setattr__(self, "compounds", _normalize_compounds(self.compounds))
        seed_indices = [int(index) for index in self.seed_compound_indices]
        if len(seed_indices) != len(set(seed_indices)):
            raise ValueError("seed_compound_indices must not contain duplicates.")
        if self.restrict_seeds and not seed_indices:
            raise ValueError("At least one seed compound is required when seed restriction is enabled.")
        if not self.restrict_seeds and seed_indices:
            raise ValueError("seed_compound_indices must be empty when seed restriction is disabled.")
        if not set(seed_indices).issubset(compound.compound_index for compound in self.compounds):
            raise ValueError("Seed compounds must be included in the percolation network.")
        object.__setattr__(self, "seed_compound_indices", seed_indices)
        if self.cutoff <= 0:
            raise ValueError("cutoff must be > 0.")
        if self.max_depth < 1:
            raise ValueError("max_depth must be >= 1.")
        if self.direction not in {0, 1, 2}:
            raise ValueError("direction must be 0 (undirected), 1 (donor-to-acceptor), or 2 (acceptor-to-donor).")
        if self.fit_min_depth < 1:
            raise ValueError("fit_min_depth must be >= 1.")
        if self.fit_max_depth != -1 and self.fit_max_depth < self.fit_min_depth:
            raise ValueError("fit_max_depth must be -1 or >= fit_min_depth.")


def _normalize_compounds(compounds: list[PercolationCompoundSelection]) -> list[PercolationCompoundSelection]:
    if not compounds:
        raise ValueError("compounds must not be empty.")
    indices = [compound.compound_index for compound in compounds]
    if len(indices) != len(set(indices)):
        raise ValueError("compounds must not repeat the same compound index.")
    return list(compounds)


def _fit_power_law(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    valid = (x > 0) & (y > 0) & np.isfinite(x) & np.isfinite(y)
    if np.count_nonzero(valid) < 2:
        return np.nan, np.nan
    return tuple(np.polyfit(np.log(x[valid]), np.log(y[valid]), 1))


def _count_components(neighbours):
    n_nodes = len(neighbours)
    visited = np.zeros(n_nodes, dtype=bool)
    count = 0
    for seed in range(n_nodes):
        if visited[seed]:
            continue
        count += 1
        stack = [seed]
        visited[seed] = True
        while stack:
            node = stack.pop()
            for neighbour in neighbours[node]:
                if not visited[neighbour]:
                    visited[neighbour] = True
                    stack.append(neighbour)
    return count


class PercolationAnalysis(BaseAnalysis):
    """Hydrogen-bond percolation pathway analysis."""

    def prompt_config(self, provider=None):
        provider = self.get_input_provider(provider)
        compounds = []
        for index, compound in self.compound_selection(
            role="included",
            multi=True,
            prompt_text="Choose the compounds to include in the percolation analysis (comma-separated numbers): ",
            provider=provider,
        ):
            compounds.append(
                PercolationCompoundSelection(
                    compound_index=index,
                    acceptor_labels=self.atom_selection(
                        compound=compound,
                        prompt_text="Which atom(s) in compound {compound_num} ({compound_name}) are acceptors? "
                        "(comma-separated, blank for none) ",
                        allow_empty=True,
                        provider=provider,
                    ),
                    proton_labels=self.atom_selection(
                        compound=compound,
                        prompt_text="Which hydrogen atom(s) in compound {compound_num} ({compound_name}) can be donated? "
                        "(comma-separated, blank for none) ",
                        allow_empty=True,
                        provider=provider,
                    ),
                )
            )

        restrict_seeds = provider.ask_bool("Restrict pathway seeds to selected compounds?", False)
        seed_compound_indices = []
        if restrict_seeds:
            seed_compound_indices = [
                index
                for index, _ in self.compound_selection(
                    role="seed",
                    multi=True,
                    prompt_text="Choose the seed compounds (comma-separated numbers): ",
                    provider=provider,
                )
            ]

        return PercolationConfig(
            compounds=compounds,
            restrict_seeds=restrict_seeds,
            seed_compound_indices=seed_compound_indices,
            cutoff=provider.ask_float(
                "Enter the hydrogen-bond cutoff distance (Angstrom): ", 2.5, minval=1e-12
            ),
            max_depth=provider.ask_int(
                "Enter the maximum number of hydrogen-bond steps to consider: ", 5, minval=1
            ),
            direction=provider.ask_int(
                "Choose the pathway direction (0: undirected, 1: donor-to-acceptor, 2: acceptor-to-donor): ",
                0,
                minval=0,
                maxval=2,
            ),
            fit_min_depth=provider.ask_int("Enter the minimum fit depth: ", 2, minval=1),
            fit_max_depth=provider.ask_int(
                "Enter the maximum fit depth (-1 for no limit): ",
                -1,
                display_default="all",
                minval=-1,
            ),
        )

    def configure(self, config: PercolationConfig):
        self.bind_config(config)
        self.compound_specs = self._resolve_compound_specs(self.compounds)
        acceptors = self.selection_entries({c.compound_index: c.acceptor_labels for c in self.compounds if c.acceptor_labels})
        donors = self.selection_entries({c.compound_index: c.proton_labels for c in self.compounds if c.proton_labels})
        seeds = self.selection_entries(dict.fromkeys(self.seed_compound_indices, []))
        compounds, sites = selection_name(("a", acceptors), ("d", donors)).split("_[", 1)
        seed_part = "_seed-" + "+".join(token for token, _ in seeds) if seeds else ""
        self.output_selection = f"{compounds}{seed_part}_[{sites.replace('_', ']_[')}"
        selected_seed_indices = set(self.seed_compound_indices) if self.restrict_seeds else set()
        self.seed_keys = {
            key
            for compound, (key, _, _) in zip(self.compounds, self.compound_specs)
            if not selected_seed_indices or compound.compound_index in selected_seed_indices
        }
        self.rebuild_runtime_state()

        if self.n_nodes == 0:
            raise ValueError("No molecules matched the selected compounds in the initial frame.")
        if self.acceptor_indices.size == 0:
            raise ValueError("No acceptor atoms matched the selected compounds and labels in the initial frame.")
        if self.proton_indices.size == 0:
            raise ValueError("No proton atoms matched the selected compounds and labels in the initial frame.")
        if self.seed_ids.size == 0:
            raise ValueError("No molecules matched the selected seed compounds in the initial frame.")

        self.depth_counts = np.zeros(self.max_depth, dtype=np.float64)
        self.reach_counts = np.zeros(self.max_depth, dtype=np.int64)
        self.shell_r2_sum = np.zeros(self.max_depth, dtype=np.float64)
        self.shell_r2_count = np.zeros(self.max_depth, dtype=np.int64)
        self.total_seeds = 0
        self.out_degree_sum = 0.0
        self.out_degree_count = 0
        self.out_degree2_count = 0
        self.out_branch_count = 0
        self.in_degree_sum = 0.0
        self.in_degree_count = 0
        self.in_degree2_count = 0
        self.in_branch_count = 0
        self.degree_sum = 0.0
        self.degree_count = 0
        self.degree2_count = 0
        self.branch_count = 0
        self.loop_density_sum = 0.0
        self.loop_density_count = 0
        self.mode_label = {
            0: "undir",
            1: "don-acc",
            2: "acc-don",
        }[self.direction]
        self.mark_configured()

    def _resolve_compound_specs(self, compounds):
        topology_frame = self.traj.topology_frame
        compound_indices = [compound.compound_index for compound in compounds]
        resolved = {
            index: pair
            for index, pair in zip(compound_indices, self.resolve_compound_types(compound_indices))
        }

        specs = []
        for compound in compounds:
            compound_type, key = resolved[compound.compound_index]
            acceptor_local_indices = tuple()
            if compound.acceptor_labels:
                acceptor_local_indices = tuple(
                    topology_frame.resolve_selection(compound_type, compound.acceptor_labels).local_indices
                )
                if not acceptor_local_indices:
                    raise ValueError(
                        f"No acceptor atoms matched labels {compound.acceptor_labels} in compound type {compound_type.formula}."
                    )

            proton_local_indices = tuple()
            if compound.proton_labels:
                proton_local_indices = tuple(
                    topology_frame.resolve_selection(compound_type, compound.proton_labels).local_indices
                )
                if not proton_local_indices:
                    raise ValueError(
                        f"No proton atoms matched labels {compound.proton_labels} in compound type {compound_type.formula}."
                    )

            specs.append((key, acceptor_local_indices, proton_local_indices))
        return tuple(specs)

    def rebuild_runtime_state(self):
        topology_frame = self.traj.topology_frame
        acceptor_parts = []
        acceptor_owner_parts = []
        proton_parts = []
        proton_owner_parts = []
        representative_parts = []
        seed_parts = []
        next_node = 0

        for compound_key, acceptor_local_indices, proton_local_indices in self.compound_specs:
            if not topology_frame.has_compound_type_key(compound_key):
                continue

            compound_type = topology_frame.get_compound_type_by_key(compound_key)
            molecule_atom_ids = topology_frame.get_molecule_atom_ids(compound_type)
            molecule_count = len(molecule_atom_ids)
            if molecule_count == 0:
                continue

            owner_ids = np.arange(next_node, next_node + molecule_count, dtype=np.int32)
            if compound_key in self.seed_keys:
                seed_parts.append(owner_ids)
            if acceptor_local_indices:
                acceptor_atom_ids = (
                    molecule_atom_ids[:, list(acceptor_local_indices)].reshape(-1).astype(np.int32, copy=False)
                )
                acceptor_parts.append(acceptor_atom_ids)
                acceptor_owner_parts.append(np.repeat(owner_ids, len(acceptor_local_indices)))
                representative_parts.append(molecule_atom_ids[:, acceptor_local_indices[0]].astype(np.int32, copy=False))
            else:
                representative_parts.append(molecule_atom_ids[:, proton_local_indices[0]].astype(np.int32, copy=False))

            if proton_local_indices:
                proton_atom_ids = (
                    molecule_atom_ids[:, list(proton_local_indices)].reshape(-1).astype(np.int32, copy=False)
                )
                proton_parts.append(proton_atom_ids)
                proton_owner_parts.append(np.repeat(owner_ids, len(proton_local_indices)))

            next_node += molecule_count

        self.n_nodes = next_node
        self.acceptor_indices = (
            np.concatenate(acceptor_parts) if acceptor_parts else np.empty(0, dtype=np.int32)
        )
        self.acceptor_owner_ids = (
            np.concatenate(acceptor_owner_parts) if acceptor_owner_parts else np.empty(0, dtype=np.int32)
        )
        self.proton_indices = (
            np.concatenate(proton_parts) if proton_parts else np.empty(0, dtype=np.int32)
        )
        self.proton_owner_ids = (
            np.concatenate(proton_owner_parts) if proton_owner_parts else np.empty(0, dtype=np.int32)
        )
        self.representative_atom_ids = (
            np.concatenate(representative_parts) if representative_parts else np.empty(0, dtype=np.int32)
        )
        self.seed_ids = np.concatenate(seed_parts) if seed_parts else np.empty(0, dtype=np.int32)

    def post_compound_update(self):
        self.rebuild_runtime_state()
        return self.n_nodes > 0 and self.acceptor_indices.size > 0 and self.proton_indices.size > 0

    def process_frame(self):
        if self.n_nodes == 0 or self.acceptor_indices.size == 0 or self.proton_indices.size == 0:
            return

        tree = cKDTree(self.traj.coords[self.acceptor_indices], boxsize=self.traj.box_size)
        nearby_acceptors = tree.query_ball_point(self.traj.coords[self.proton_indices], r=self.cutoff)
        neighbours = [set() for _ in range(self.n_nodes)]

        for proton_position, acceptor_positions in enumerate(nearby_acceptors):
            donor = int(self.proton_owner_ids[proton_position])
            for acceptor_position in acceptor_positions:
                acceptor = int(self.acceptor_owner_ids[acceptor_position])
                if acceptor == donor:
                    continue
                if self.direction == 2:
                    source, target = acceptor, donor
                else:
                    source, target = donor, acceptor
                neighbours[source].add(target)
                if self.direction == 0:
                    neighbours[target].add(source)

        degrees = np.array([len(nbrs) for nbrs in neighbours], dtype=np.int32)
        if self.direction != 0:
            in_degrees = np.zeros(self.n_nodes, dtype=np.int32)
            for targets in neighbours:
                in_degrees[list(targets)] += 1
            self.out_degree_sum += float(degrees.sum())
            self.out_degree_count += int(len(degrees))
            self.out_degree2_count += int(np.count_nonzero(degrees == 2))
            self.out_branch_count += int(np.count_nonzero(degrees >= 3))
            self.in_degree_sum += float(in_degrees.sum())
            self.in_degree_count += int(len(in_degrees))
            self.in_degree2_count += int(np.count_nonzero(in_degrees == 2))
            self.in_branch_count += int(np.count_nonzero(in_degrees >= 3))
        else:
            self.degree_sum += float(degrees.sum())
            self.degree_count += int(len(degrees))
            self.degree2_count += int(np.count_nonzero(degrees == 2))
            self.branch_count += int(np.count_nonzero(degrees >= 3))
            edge_count = int(degrees.sum() // 2)
            component_count = _count_components(neighbours)
            self.loop_density_sum += (edge_count - self.n_nodes + component_count) / self.n_nodes
            self.loop_density_count += 1

        self.total_seeds += len(self.seed_ids)
        representative_coords = self.traj.coords[self.representative_atom_ids]
        box = self.traj.box_size
        for seed in self.seed_ids:
            seed = int(seed)
            visited = np.zeros(self.n_nodes, dtype=bool)
            visited[seed] = True
            frontier = np.array([seed], dtype=np.int32)
            seed_position = representative_coords[seed]
            for depth in range(self.max_depth):
                next_frontier = set()
                for node in frontier:
                    next_frontier.update(neighbours[node])
                next_nodes = np.fromiter(
                    (node for node in next_frontier if not visited[node]),
                    dtype=np.int32,
                )
                if next_nodes.size == 0:
                    break
                self.depth_counts[depth] += next_nodes.size
                self.reach_counts[depth] += 1
                deltas = minimum_image(representative_coords[next_nodes] - seed_position, box)
                self.shell_r2_sum[depth] += float(np.sum(deltas * deltas))
                self.shell_r2_count[depth] += next_nodes.size
                visited[next_nodes] = True
                frontier = next_nodes

    def postprocess(self):
        if self.total_seeds == 0:
            console.warn("No eligible hydrogen-bond seeds were accumulated.")
            return

        shell_counts = self.depth_counts / self.total_seeds
        a_n = 1.0 + np.cumsum(shell_counts)
        r_n = np.full(self.max_depth, np.nan, dtype=np.float64)
        valid_r = self.shell_r2_count > 0
        r_n[valid_r] = np.sqrt(self.shell_r2_sum[valid_r] / self.shell_r2_count[valid_r])

        console.info("S(n): average number of nodes first reached at exactly n steps.")
        console.info("A(n): average number reachable within n steps, including the seed.")
        console.info("R(n): RMS distance to nodes first reached at n steps.")
        for depth, shell_count in enumerate(shell_counts, start=1):
            summary = f"S(n)={shell_count:.6f}, A(n)={a_n[depth - 1]:.6f}"
            r_value = r_n[depth - 1]
            if np.isfinite(r_value):
                summary += f", R(n)={r_value:.6f}"
            else:
                summary += ", R(n)=nan"
            console.key_value(f"Depth {depth}", summary, indent=2)

        rows = [(0, 0.0, 1.0, 0.0)]
        rows.extend(
            (depth, shell_count, a_n[depth - 1], r_n[depth - 1])
            for depth, shell_count in enumerate(shell_counts, start=1)
        )
        filename = write_table(
            f"perc_{self.mode_label}_{self.output_selection}.csv",
            headers=["n", "S(n)", "A(n)", "R(n)"],
            data=rows,
        )

        reach_filename = write_table(
            f"perc_reach_{self.mode_label}_{self.output_selection}.csv",
            headers=["n", "count", "P_reach(n)"],
            data=(
                (depth, count, count / self.total_seeds)
                for depth, count in enumerate(self.reach_counts, start=1)
            ),
        )
        console.info("P_reach(n): fraction of seed samples that reach depth n.")

        depths = np.arange(1, self.max_depth + 1, dtype=float)
        fit_mask = depths >= self.fit_min_depth
        if self.fit_max_depth != -1:
            fit_mask &= depths <= self.fit_max_depth
        d_n, _ = _fit_power_law(depths[fit_mask], a_n[fit_mask])
        r_slope, _ = _fit_power_law(depths[fit_mask], r_n[fit_mask])
        d_min = np.nan
        if np.isfinite(r_slope) and r_slope != 0:
            d_min = 1.0 / r_slope
        d_f = d_n * d_min if np.isfinite(d_n) and np.isfinite(d_min) else np.nan

        console.info("d_n: spreading exponent fitted from A(n) ~ n^d_n.")
        console.key_value("d_n", f"{d_n:.6f}" if np.isfinite(d_n) else "nan")
        console.info("d_min: shortest-path exponent from R(n) ~ n^(1/d_min).")
        console.key_value("d_min", f"{d_min:.6f}" if np.isfinite(d_min) else "nan")
        console.info("d_f: estimated fractal dimension d_n * d_min.")
        console.key_value("d_f", f"{d_f:.6f}" if np.isfinite(d_f) else "nan")

        if self.direction != 0:
            mean_out_degree = self.out_degree_sum / self.out_degree_count if self.out_degree_count else np.nan
            mean_in_degree = self.in_degree_sum / self.in_degree_count if self.in_degree_count else np.nan
            f_out_degree2 = self.out_degree2_count / self.out_degree_count if self.out_degree_count else np.nan
            f_in_degree2 = self.in_degree2_count / self.in_degree_count if self.in_degree_count else np.nan
            f_out_branch = self.out_branch_count / self.out_degree_count if self.out_degree_count else np.nan
            f_in_branch = self.in_branch_count / self.in_degree_count if self.in_degree_count else np.nan

            console.info("Mean in/out-degree: average incoming/outgoing edges over all included nodes.")
            console.info("Degree-2 and branch fractions count nodes with degree 2 and degree >= 3.")
            console.key_value("mean out-degree", f"{mean_out_degree:.6f}" if np.isfinite(mean_out_degree) else "nan")
            console.key_value("mean in-degree", f"{mean_in_degree:.6f}" if np.isfinite(mean_in_degree) else "nan")
            console.key_value("f_out_degree2", f"{f_out_degree2:.6f}" if np.isfinite(f_out_degree2) else "nan")
            console.key_value("f_in_degree2", f"{f_in_degree2:.6f}" if np.isfinite(f_in_degree2) else "nan")
            console.key_value("f_out_branch", f"{f_out_branch:.6f}" if np.isfinite(f_out_branch) else "nan")
            console.key_value("f_in_branch", f"{f_in_branch:.6f}" if np.isfinite(f_in_branch) else "nan")
        else:
            mean_degree = self.degree_sum / self.degree_count if self.degree_count else np.nan
            f_degree2 = self.degree2_count / self.degree_count if self.degree_count else np.nan
            f_branch = self.branch_count / self.degree_count if self.degree_count else np.nan
            loop_density = self.loop_density_sum / self.loop_density_count if self.loop_density_count else np.nan

            console.info("Mean degree: average number of edges over all included nodes.")
            console.info("f_degree2 and f_branch: fractions with degree 2 and degree >= 3.")
            console.key_value("mean degree", f"{mean_degree:.6f}" if np.isfinite(mean_degree) else "nan")
            console.key_value("f_degree2", f"{f_degree2:.6f}" if np.isfinite(f_degree2) else "nan")
            console.key_value("f_branch", f"{f_branch:.6f}" if np.isfinite(f_branch) else "nan")
            console.info("Loop density is the undirected cycle rank per node.")
            console.key_value("loop density", f"{loop_density:.6f}" if np.isfinite(loop_density) else "nan")

        console.success(f"Saved percolation results to {filename.name}")
        console.success(f"Saved pathway reach to {reach_filename.name}")
