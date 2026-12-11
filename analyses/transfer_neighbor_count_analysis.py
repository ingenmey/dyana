from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from analyses.common.base_analysis import BaseAnalysis, FrameLoopConfig
from analyses.common.transfer_events import read_transfer_events
from core.geometry import minimum_image
from io_support.console import console
from io_support.output_writer import compound_tokens, resolve_output_path, selection_name, write_table


@dataclass(frozen=True)
class ObservedSiteConfig:
    compound_index: int
    labels: list[str]
    cutoff: float
    nearest_count: int = 0

    def __post_init__(self):
        if self.compound_index < 0:
            raise ValueError("compound_index must be >= 0.")
        if not self.labels:
            raise ValueError("labels must not be empty.")
        if self.cutoff <= 0:
            raise ValueError("cutoff must be positive.")
        if self.nearest_count < 0:
            raise ValueError("nearest_count must be >= 0.")


@dataclass(frozen=True)
class TransferNeighborCountConfig:
    event_file: str
    window: int
    observed_sites: list[ObservedSiteConfig]
    histogram_offsets: list[int]

    def __post_init__(self):
        if not str(self.event_file).strip():
            raise ValueError("event_file must not be empty.")
        if self.window < 0:
            raise ValueError("window must be >= 0.")
        if not self.observed_sites:
            raise ValueError("observed_sites must not be empty.")
        if not self.histogram_offsets:
            raise ValueError("histogram_offsets must not be empty.")
        if len(set(self.histogram_offsets)) != len(self.histogram_offsets):
            raise ValueError("histogram_offsets must not contain duplicates.")
        if any(abs(offset) > self.window for offset in self.histogram_offsets):
            raise ValueError("histogram_offsets must lie within the transfer-event window.")


class TransferNeighborCountAnalysis(BaseAnalysis):
    """Average donor/acceptor neighbour counts around accepted proton transfers."""

    def setup(self):
        console.info("This analysis assumes a static topology consistent with the proton transfer event list.")
        console.info("Per-frame molecule recognition is disabled; only coordinates are updated during the frame loop.")
        super().setup()

    def prompt_config(self, provider=None):
        input_provider = self.get_input_provider(provider)
        event_file = input_provider.ask_str(
            "Enter the path to the proton transfer event list: ",
        ).strip()
        window = input_provider.ask_int(
            "Enter the frame window tau around each transfer event: ",
            50,
            minval=0,
        )

        observed_sites = []
        observed_index = 1
        while True:
            compound_index, compound_type = self.compound_selection(
                role="observed",
                multi=False,
                prompt_text=f"Choose the observed compound for neighbour type {observed_index} (number): ",
                provider=input_provider,
            )
            labels = self.atom_selection(
                role="observed",
                compound=compound_type,
                prompt_text=(
                    f"Which atom(s) in observed compound {compound_type.type_id + 1} ({compound_type.formula}) "
                    f"belong to neighbour type {observed_index}? (comma-separated) "
                ),
                provider=input_provider,
            )
            cutoff = input_provider.ask_float(
                "Neighbour cutoff distance Angstrom: ",
                default=3.5,
                minval=0.1,
            )
            nearest_count = 0
            if input_provider.ask_bool("Track distances to the closest atoms of this neighbour type?", False):
                nearest_count = input_provider.ask_int(
                    "Number of closest atoms to track: ",
                    default=1,
                    minval=1,
                )
            observed_sites.append(
                ObservedSiteConfig(
                    compound_index=compound_index,
                    labels=labels,
                    cutoff=cutoff,
                    nearest_count=nearest_count,
                )
            )
            if not input_provider.ask_bool("Add another observed neighbour type?", False):
                break
            observed_index += 1

        default_offsets = sorted({-window, 0, window})
        while True:
            answer = input_provider.ask_str(
                "Time offsets for neighbour-count histograms (comma-separated frames): ",
                default=", ".join(str(offset) for offset in default_offsets),
            )
            try:
                histogram_offsets = [int(value.strip()) for value in answer.split(",") if value.strip()]
            except ValueError:
                console.warn("Please enter a comma-separated list of integers.")
                continue
            if not histogram_offsets:
                console.warn("Please enter at least one time offset.")
            elif len(set(histogram_offsets)) != len(histogram_offsets):
                console.warn("Time offsets must not contain duplicates.")
            elif any(abs(offset) > window for offset in histogram_offsets):
                console.warn(f"Time offsets must lie between {-window} and {window}.")
            else:
                histogram_offsets.sort()
                break

        return TransferNeighborCountConfig(
            event_file=event_file,
            window=window,
            observed_sites=observed_sites,
            histogram_offsets=histogram_offsets,
        )

    def configure(self, config: TransferNeighborCountConfig):
        self.bind_config(config)
        self.allow_compound_update = False

        topology_frame = self.traj.topology_frame
        tokens = compound_tokens(self.get_compound_types())
        self.observed_sites_runtime = []
        for observed_site in self.observed_sites:
            (compound_type, compound_key), = self.resolve_compound_types([observed_site.compound_index])
            selection = topology_frame.resolve_selection(compound_type, observed_site.labels)
            if len(selection.local_indices) == 0:
                raise ValueError("Observed-site selection matched no atoms in the initial frame.")
            self.observed_sites_runtime.append(
                {
                    "compound_key": compound_key,
                    "compound_type": compound_type,
                    "formula": compound_type.formula,
                    "token": tokens[compound_key],
                    "labels": list(observed_site.labels),
                    "cutoff": observed_site.cutoff,
                    "nearest_count": observed_site.nearest_count,
                    "local_indices": tuple(selection.local_indices),
                    "atom_ids": np.empty(0, dtype=np.int32),
                }
            )

        self.rebuild_runtime_state()
        self.hydrogen_ids = np.flatnonzero(np.asarray(self.traj.symbols) == "H").astype(np.int32)
        self.transfer_events = read_transfer_events(self.event_file, self.traj.topology_frame)
        if not self.transfer_events:
            raise ValueError("No transfer events were found in the given event list.")

        first_event_frame = min(event[0] for event in self.transfer_events) + 1
        last_event_frame = max(event[0] for event in self.transfer_events) + 1
        self.auto_start_frame = max(1, first_event_frame - self.window)
        self.auto_end_frame = last_event_frame + self.window
        self._next_event_index = 0
        self._active_events = []

        n_offsets = 2 * self.window + 1
        self.sample_count = np.zeros(n_offsets, dtype=np.int64)
        self.distance_donor_acceptor_sum = np.zeros(n_offsets, dtype=np.float64)
        self.distance_proton_donor_sum = np.zeros(n_offsets, dtype=np.float64)
        self.distance_proton_acceptor_sum = np.zeros(n_offsets, dtype=np.float64)
        self.dihedral_sum = np.zeros(n_offsets, dtype=np.float64)
        self.dihedral_samples = np.zeros(n_offsets, dtype=np.int64)
        self.oho_angle_sum = np.zeros(n_offsets, dtype=np.float64)
        self.oho_angle_samples = np.zeros(n_offsets, dtype=np.int64)
        for observed_site in self.observed_sites_runtime:
            observed_site["donor_sum"] = np.zeros(n_offsets, dtype=np.float64)
            observed_site["acceptor_sum"] = np.zeros(n_offsets, dtype=np.float64)
            observed_site["donor_histograms"] = {offset: {} for offset in self.histogram_offsets}
            observed_site["acceptor_histograms"] = {offset: {} for offset in self.histogram_offsets}
            shape = (n_offsets, observed_site["nearest_count"])
            observed_site["donor_nearest_sum"] = np.zeros(shape, dtype=np.float64)
            observed_site["acceptor_nearest_sum"] = np.zeros(shape, dtype=np.float64)
            observed_site["donor_nearest_samples"] = np.zeros(shape, dtype=np.int64)
            observed_site["acceptor_nearest_samples"] = np.zeros(shape, dtype=np.int64)
            observed_site["same_nearest_count"] = np.zeros(shape, dtype=np.int64)
            observed_site["same_nearest_samples"] = np.zeros(shape, dtype=np.int64)
        self.mark_configured()

        console.key_value("Loaded transfer events", len(self.transfer_events))
        console.key_value("Frame window", f"-{self.window} .. +{self.window}")
        console.key_value("Histogram offsets", ", ".join(str(offset) for offset in self.histogram_offsets))
        console.info("Observed neighbour types:")
        for observed_index, observed_site in enumerate(self.observed_sites_runtime, start=1):
            nearest = (
                f", nearest ranks 1..{observed_site['nearest_count']}"
                if observed_site["nearest_count"]
                else ""
            )
            console.key_value(
                f"N{observed_index}",
                (
                    f"{'+'.join(observed_site['labels'])} in {observed_site['formula']} "
                    f"(r<{observed_site['cutoff']:g}{nearest})"
                ),
                indent=2,
            )

    def rebuild_runtime_state(self):
        topology_frame = self.traj.topology_frame
        for observed_site in self.observed_sites_runtime:
            observed_site["compound_type"] = topology_frame.get_compound_type_by_key(observed_site["compound_key"])
            observed_site["atom_ids"] = topology_frame.get_atom_ids_for_local_indices(
                observed_site["compound_type"],
                observed_site["local_indices"],
            )

    def prompt_frame_loop_config(self, provider=None):
        console.info(
            f"Processing frames {self.auto_start_frame} to {self.auto_end_frame} to cover the event windows."
        )
        return FrameLoopConfig(
            start_frame=self.auto_start_frame,
            nframes=self.auto_end_frame - self.auto_start_frame + 1,
            frame_stride=1,
            update_compounds=False,
        )

    def configure_frame_loop(self, frame_loop):
        if frame_loop.frame_stride != 1:
            raise ValueError("Transfer-neighbour counting requires frame_stride = 1.")
        frame_loop = FrameLoopConfig(
            start_frame=frame_loop.start_frame,
            nframes=frame_loop.nframes,
            frame_stride=1,
            update_compounds=False,
        )
        return super().configure_frame_loop(frame_loop)

    def process_frame(self):
        while (
            self._next_event_index < len(self.transfer_events)
            and self.transfer_events[self._next_event_index][0] - self.window <= self.frame_idx
        ):
            self._active_events.append(self.transfer_events[self._next_event_index])
            self._next_event_index += 1

        if self._active_events:
            self._active_events = [
                event for event in self._active_events
                if event[0] + self.window >= self.frame_idx
            ]
        if not self._active_events:
            return

        site_atom_ids = np.unique(
            np.array(
                [
                    atom_id
                    for _, _, donor_atom_id, acceptor_atom_id in self._active_events
                    for atom_id in (donor_atom_id, acceptor_atom_id)
                ],
                dtype=np.int32,
            )
        )
        neighbor_data = self._build_neighbor_data(site_atom_ids)
        outer_hydrogen_candidates = {}
        if self.hydrogen_ids.size:
            hydrogen_tree = cKDTree(self.traj.coords[self.hydrogen_ids], boxsize=self.traj.box_size)
            candidate_count = min(2, self.hydrogen_ids.size)
            _, positions = hydrogen_tree.query(self.traj.coords[site_atom_ids], k=candidate_count)
            positions = np.asarray(positions)
            if candidate_count == 1:
                positions = positions[:, None]
            outer_hydrogen_candidates = {
                int(atom_id): self.hydrogen_ids[positions[index]]
                for index, atom_id in enumerate(site_atom_ids)
            }

        for event_frame, proton_atom_id, donor_atom_id, acceptor_atom_id in self._active_events:
            offset = self.frame_idx - event_frame
            offset_index = offset + self.window
            for observed_site in self.observed_sites_runtime:
                neighbors, nearest_candidates = neighbor_data[id(observed_site)]
                donor_neighbors = neighbors[donor_atom_id]
                acceptor_neighbors = neighbors[acceptor_atom_id]
                donor_count = len(donor_neighbors)
                acceptor_count = len(acceptor_neighbors)
                if acceptor_atom_id in donor_neighbors:
                    donor_count -= 1
                if proton_atom_id in donor_neighbors:
                    donor_count -= 1
                if donor_atom_id in acceptor_neighbors:
                    acceptor_count -= 1
                if proton_atom_id in acceptor_neighbors:
                    acceptor_count -= 1

                observed_site["donor_sum"][offset_index] += donor_count
                observed_site["acceptor_sum"][offset_index] += acceptor_count
                if offset in observed_site["donor_histograms"]:
                    donor_histogram = observed_site["donor_histograms"][offset]
                    acceptor_histogram = observed_site["acceptor_histograms"][offset]
                    donor_histogram[donor_count] = donor_histogram.get(donor_count, 0) + 1
                    acceptor_histogram[acceptor_count] = acceptor_histogram.get(acceptor_count, 0) + 1

                nearest_count = observed_site["nearest_count"]
                if nearest_count:
                    selected_ids = []
                    for site_atom_id, excluded_atom_id, distance_sum, distance_samples in (
                        (
                            donor_atom_id,
                            acceptor_atom_id,
                            observed_site["donor_nearest_sum"],
                            observed_site["donor_nearest_samples"],
                        ),
                        (
                            acceptor_atom_id,
                            donor_atom_id,
                            observed_site["acceptor_nearest_sum"],
                            observed_site["acceptor_nearest_samples"],
                        ),
                    ):
                        candidate_ids, distances = nearest_candidates[site_atom_id]
                        valid = (candidate_ids != excluded_atom_id) & (candidate_ids != proton_atom_id)
                        ids = candidate_ids[valid][:nearest_count]
                        selected_ids.append(ids)
                        selected_distances = distances[valid][:nearest_count]
                        distance_sum[offset_index, :len(ids)] += selected_distances
                        distance_samples[offset_index, :len(ids)] += 1

                    shared_ranks = min(len(selected_ids[0]), len(selected_ids[1]))
                    observed_site["same_nearest_count"][offset_index, :shared_ranks] += (
                        selected_ids[0][:shared_ranks] == selected_ids[1][:shared_ranks]
                    )
                    observed_site["same_nearest_samples"][offset_index, :shared_ranks] += 1

            self.distance_donor_acceptor_sum[offset_index] += self._distance_between(donor_atom_id, acceptor_atom_id)
            self.distance_proton_donor_sum[offset_index] += self._distance_between(proton_atom_id, donor_atom_id)
            self.distance_proton_acceptor_sum[offset_index] += self._distance_between(proton_atom_id, acceptor_atom_id)

            donor_vector = minimum_image(
                self.traj.coords[donor_atom_id] - self.traj.coords[proton_atom_id],
                self.traj.box_size,
            )
            acceptor_vector = minimum_image(
                self.traj.coords[acceptor_atom_id] - self.traj.coords[proton_atom_id],
                self.traj.box_size,
            )
            vector_norms = np.linalg.norm(donor_vector) * np.linalg.norm(acceptor_vector)
            if vector_norms > 1e-12:
                cosine = np.clip(np.dot(donor_vector, acceptor_vector) / vector_norms, -1.0, 1.0)
                self.oho_angle_sum[offset_index] += np.degrees(np.arccos(cosine))
                self.oho_angle_samples[offset_index] += 1

            donor_outer = next(
                (int(atom_id) for atom_id in outer_hydrogen_candidates.get(donor_atom_id, ())
                 if atom_id != proton_atom_id),
                -1,
            )
            acceptor_outer = next(
                (int(atom_id) for atom_id in outer_hydrogen_candidates.get(acceptor_atom_id, ())
                 if atom_id != proton_atom_id),
                -1,
            )
            if donor_outer >= 0 and acceptor_outer >= 0 and donor_outer != acceptor_outer:
                axis = minimum_image(
                    self.traj.coords[acceptor_atom_id] - self.traj.coords[donor_atom_id],
                    self.traj.box_size,
                )
                donor_outer_vector = minimum_image(
                    self.traj.coords[donor_outer] - self.traj.coords[donor_atom_id],
                    self.traj.box_size,
                )
                acceptor_outer_vector = minimum_image(
                    self.traj.coords[acceptor_outer] - self.traj.coords[acceptor_atom_id],
                    self.traj.box_size,
                )
                donor_normal = np.cross(donor_outer_vector, axis)
                acceptor_normal = np.cross(axis, acceptor_outer_vector)
                normal_norms = np.linalg.norm(donor_normal) * np.linalg.norm(acceptor_normal)
                if normal_norms > 1e-12:
                    cosine = np.clip(np.dot(donor_normal, acceptor_normal) / normal_norms, -1.0, 1.0)
                    self.dihedral_sum[offset_index] += np.degrees(np.arccos(cosine))
                    self.dihedral_samples[offset_index] += 1
            self.sample_count[offset_index] += 1

    def _build_neighbor_data(self, site_atom_ids: np.ndarray) -> dict:
        coords = self.traj.coords
        box = self.traj.box_size
        topology_frame = self.traj.topology_frame
        atom_to_type_id = topology_frame.atom_to_type_id
        atom_to_molecule_index = topology_frame.atom_to_molecule_index
        site_coords = coords[site_atom_ids]
        neighbor_data = {}

        for observed_site in self.observed_sites_runtime:
            neighbors = {int(atom_id): set() for atom_id in site_atom_ids}
            nearest_count = observed_site["nearest_count"]
            nearest_candidates = {
                int(atom_id): (np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float64))
                for atom_id in site_atom_ids
            } if nearest_count else {}
            atom_ids = observed_site["atom_ids"]
            if atom_ids.size == 0:
                neighbor_data[id(observed_site)] = (neighbors, nearest_candidates)
                continue

            tree = cKDTree(coords[atom_ids], boxsize=box)
            neighbors_by_site = tree.query_ball_point(site_coords, observed_site["cutoff"])
            if nearest_count:
                query_count = min(nearest_count + len(observed_site["local_indices"]) + 2, len(atom_ids))
                distances_by_site, positions_by_site = tree.query(site_coords, k=query_count)
                distances_by_site = np.asarray(distances_by_site)
                positions_by_site = np.asarray(positions_by_site)
                if query_count == 1:
                    distances_by_site = distances_by_site[:, None]
                    positions_by_site = positions_by_site[:, None]

            for site_position, site_atom_id in enumerate(site_atom_ids):
                site_atom_id = int(site_atom_id)
                site_type_id = int(atom_to_type_id[site_atom_id])
                site_molecule_index = int(atom_to_molecule_index[site_atom_id])
                for neighbor_position in neighbors_by_site[site_position]:
                    neighbor_atom_id = int(atom_ids[neighbor_position])
                    if neighbor_atom_id == site_atom_id:
                        continue
                    if observed_site["compound_type"].type_id == site_type_id:
                        if int(atom_to_molecule_index[neighbor_atom_id]) == site_molecule_index:
                            continue
                    neighbors[site_atom_id].add(neighbor_atom_id)

                if nearest_count:
                    candidate_ids = atom_ids[positions_by_site[site_position]]
                    distances = distances_by_site[site_position]
                    valid = (candidate_ids != site_atom_id) & np.isfinite(distances) & (distances > 1e-12)
                    if observed_site["compound_type"].type_id == site_type_id:
                        valid &= atom_to_molecule_index[candidate_ids] != site_molecule_index
                    nearest_candidates[site_atom_id] = (candidate_ids[valid], distances[valid])

            neighbor_data[id(observed_site)] = (neighbors, nearest_candidates)

        return neighbor_data

    def _distance_between(self, atom_a: int, atom_b: int) -> float:
        delta = minimum_image(self.traj.coords[atom_b] - self.traj.coords[atom_a], self.traj.box_size)
        return float(np.linalg.norm(delta))

    def postprocess(self):
        if self.sample_count.sum() == 0:
            console.warn("No transfer-window neighbour counts were accumulated.")
            return

        min_samples = int(np.min(self.sample_count))
        max_samples = int(np.max(self.sample_count))
        if min_samples == max_samples:
            console.key_value("Samples per offset", min_samples)
        else:
            console.key_value("Samples per offset", f"{min_samples} .. {max_samples}")

        missing_nearest = False
        offsets = range(-self.window, self.window + 1)
        window = f"t{-self.window}to{self.window}"
        for observed_site in self.observed_sites_runtime:
            filename_part = selection_name(("o", [(observed_site["token"], observed_site["labels"])]))
            companions = ("ptnc_hist_{}.csv",)
            if observed_site["nearest_count"]:
                companions += ("ptnc_nearest_{}.csv",)
            profile_path = resolve_output_path(f"{window}_{filename_part}.csv", prefix="ptnc_", companions=companions)
            stem = profile_path.stem.removeprefix("ptnc_")
            profile_filename = write_table(
                profile_path, prepared=True,
                headers=["t", "N_donor", "N_acceptor"],
                data=(
                    (offset, donor / samples, acceptor / samples) if samples else (offset, np.nan, np.nan)
                    for offset, donor, acceptor, samples in zip(
                        offsets, observed_site["donor_sum"], observed_site["acceptor_sum"], self.sample_count
                    )
                ),
            )
            console.success(f"Saved transfer-neighbour profile to {profile_filename.name}")

            def histogram_rows(site):
                for offset in self.histogram_offsets:
                    donor = site["donor_histograms"][offset]
                    acceptor = site["acceptor_histograms"][offset]
                    samples = sum(donor.values())
                    for count in range(max(max(donor, default=0), max(acceptor, default=0)) + 1):
                        d, a = donor.get(count, 0), acceptor.get(count, 0)
                        yield offset, count, d, d / samples if samples else np.nan, a, a / samples if samples else np.nan

            histogram_filename = write_table(
                profile_path.with_name(f"ptnc_hist_{stem}.csv"), prepared=True,
                headers=[
                    "t",
                    "N",
                    "donor_frequency",
                    "donor_probability",
                    "acceptor_frequency",
                    "acceptor_probability",
                ],
                data=histogram_rows(observed_site),
            )
            console.success(f"Saved transfer-neighbour histograms to {histogram_filename.name}")

            nearest_count = observed_site["nearest_count"]
            if nearest_count:
                donor_samples = observed_site["donor_nearest_samples"]
                acceptor_samples = observed_site["acceptor_nearest_samples"]
                same_samples = observed_site["same_nearest_samples"]
                donor_distances = np.full(donor_samples.shape, np.nan)
                acceptor_distances = np.full(acceptor_samples.shape, np.nan)
                same_probability = np.full(same_samples.shape, np.nan)
                np.divide(
                    observed_site["donor_nearest_sum"],
                    donor_samples,
                    out=donor_distances,
                    where=donor_samples > 0,
                )
                np.divide(
                    observed_site["acceptor_nearest_sum"],
                    acceptor_samples,
                    out=acceptor_distances,
                    where=acceptor_samples > 0,
                )
                np.divide(
                    observed_site["same_nearest_count"],
                    same_samples,
                    out=same_probability,
                    where=same_samples > 0,
                )
                expected_samples = self.sample_count[:, None]
                missing_nearest |= bool(
                    np.any(donor_samples < expected_samples)
                    or np.any(acceptor_samples < expected_samples)
                )
                headers = ["t"]
                for rank in range(1, nearest_count + 1):
                    headers.extend((f"r{rank}_donor", f"r{rank}_acceptor", f"p{rank}_same"))
                nearest_filename = write_table(
                    profile_path.with_name(f"ptnc_nearest_{stem}.csv"), prepared=True,
                    headers=headers,
                    data=(
                        (offset, *(value for rank in zip(donor, acceptor, same) for value in rank))
                        for offset, donor, acceptor, same in zip(
                            offsets, donor_distances, acceptor_distances, same_probability
                        )
                    ),
                )
                console.success(f"Saved nearest-neighbour distance profile to {nearest_filename.name}")

        if missing_nearest:
            console.warn(
                "Some nearest-neighbour ranks were unavailable; averages use the available samples and empty ranks are NaN."
            )

        def distance_rows():
            for index, offset in enumerate(offsets):
                samples = self.sample_count[index]
                dihedral_samples = self.dihedral_samples[index]
                angle_samples = self.oho_angle_samples[index]
                yield (
                    offset,
                    self.distance_donor_acceptor_sum[index] / samples if samples else np.nan,
                    self.distance_proton_donor_sum[index] / samples if samples else np.nan,
                    self.distance_proton_acceptor_sum[index] / samples if samples else np.nan,
                    self.dihedral_sum[index] / dihedral_samples if dihedral_samples else np.nan,
                    self.oho_angle_sum[index] / angle_samples if angle_samples else np.nan,
                )

        distance_filename = write_table(
            f"ptnc_geometry_{window}.csv",
            headers=["t", "r_da", "r_pd", "r_pa", "phi_HOOH", "angle_OHO"],
            data=distance_rows(),
        )
        console.success(f"Saved transfer geometry profile to {distance_filename.name}")
