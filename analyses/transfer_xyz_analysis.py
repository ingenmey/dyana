from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from analyses.common.base_analysis import BaseAnalysis, FrameLoopConfig
from analyses.common.transfer_events import read_transfer_events
from core.geometry import minimum_image
from io_support.console import console
from io_support.output_writer import resolve_output_path


@dataclass(frozen=True)
class TransferXYZConfig:
    event_file: str
    window: int
    oxygen_cutoff: float
    cation_cutoff: float
    cation_compound_indices: list[int]
    recenter_each_frame: bool = False

    def __post_init__(self):
        if not str(self.event_file).strip():
            raise ValueError("event_file must not be empty.")
        if self.window < 0:
            raise ValueError("window must be >= 0.")
        if self.oxygen_cutoff <= 0:
            raise ValueError("oxygen_cutoff must be positive.")
        if self.cation_cutoff <= 0:
            raise ValueError("cation_cutoff must be positive.")
        if len(set(self.cation_compound_indices)) != len(self.cation_compound_indices):
            raise ValueError("cation_compound_indices must not contain duplicates.")


class TransferXYZAnalysis(BaseAnalysis):
    """Temporary XYZ trajectories around accepted proton-transfer events."""

    def setup(self):
        console.warn("PTXYZ is an explicitly temporary analysis.")
        console.info("It assumes a static topology consistent with the proton transfer event list.")
        super().setup()

    def prompt_config(self, provider=None):
        provider = self.get_input_provider(provider)
        event_file = provider.ask_str(
            "Enter the path to the proton transfer event list: ",
        ).strip()
        window = provider.ask_int("Enter the frame window tau around each transfer event: ", 50, minval=0)
        oxygen_cutoff = provider.ask_float(
            "Maximum O-O distance from either transfer oxygen (Angstrom): ",
            3.5,
            minval=0.1,
        )
        cation_cutoff = provider.ask_float(
            "Maximum O-cation distance from either transfer oxygen (Angstrom): ",
            3.5,
            minval=0.1,
        )
        cations = self.compound_selection(
            role="cation",
            multi=True,
            prompt_text="Choose the cation compounds (comma-separated numbers, empty for none): ",
            provider=provider,
        )
        recenter_each_frame = provider.ask_bool(
            "Recenter each saved frame on the transferred proton?",
            False,
        )
        return TransferXYZConfig(
            event_file,
            window,
            oxygen_cutoff,
            cation_cutoff,
            [index for index, _ in cations],
            recenter_each_frame,
        )

    def configure(self, config: TransferXYZConfig):
        self.bind_config(config)
        self.allow_compound_update = False

        self.events = read_transfer_events(self.event_file, self.traj.topology_frame)
        if not self.events:
            raise ValueError("No transfer events were found in the given event list.")

        topology = self.traj.topology_frame
        cation_ids = []
        for compound_index in self.cation_compound_indices:
            (compound, _), = self.resolve_compound_types([compound_index])
            cation_ids.extend(topology.get_molecule_atom_ids(compound).flat)
        self.cation_ids = np.asarray(cation_ids, dtype=np.int32)
        self.oxygen_ids = np.flatnonzero(np.asarray(self.traj.symbols) == "O").astype(np.int32)
        self.hydrogen_ids = np.flatnonzero(np.asarray(self.traj.symbols) == "H").astype(np.int32)

        first_frame = min(event[0] for event in self.events)
        last_frame = max(event[0] for event in self.events)
        self.auto_start_frame = max(1, first_frame + 1 - self.window)
        self.auto_end_frame = last_frame + 1 + self.window
        self._next_event = 0
        self._active_events = []
        self.event_atom_ids = [{event[1], event[2], event[3]} for event in self.events]
        self.event_outer_hydrogens = [[-1, -1] for _ in self.events]
        self._written_frames = np.zeros(len(self.events), dtype=np.int32)
        self.mark_configured()

        console.key_value("Loaded transfer events", len(self.events))
        console.key_value("Frame window", f"-{self.window} .. +{self.window}")
        console.key_value("O-O cutoff", f"{self.oxygen_cutoff:g} Angstrom")
        console.key_value("O-cation cutoff", f"{self.cation_cutoff:g} Angstrom")
        console.key_value(
            "Coordinate origin",
            "transferred proton in every frame"
            if self.recenter_each_frame
            else "transferred proton in the first saved frame",
        )

    def prompt_frame_loop_config(self, provider=None):
        console.info(f"Processing frames {self.auto_start_frame} to {self.auto_end_frame}.")
        return FrameLoopConfig(
            start_frame=self.auto_start_frame,
            nframes=self.auto_end_frame - self.auto_start_frame + 1,
            frame_stride=1,
            update_compounds=False,
        )

    def configure_frame_loop(self, frame_loop):
        if frame_loop.frame_stride != 1:
            raise ValueError("PTXYZ requires frame_stride = 1.")
        return super().configure_frame_loop(
            FrameLoopConfig(frame_loop.start_frame, frame_loop.nframes, 1, False)
        )

    def process_frame(self):
        while (
            self._next_event < len(self.events)
            and self.events[self._next_event][0] - self.window <= self.frame_idx
        ):
            self._active_events.append(self._next_event)
            self._next_event += 1

        oxygen_tree = cKDTree(self.traj.coords[self.oxygen_ids], boxsize=self.traj.box_size)
        hydrogen_tree = cKDTree(self.traj.coords[self.hydrogen_ids], boxsize=self.traj.box_size)
        cation_tree = (
            cKDTree(self.traj.coords[self.cation_ids], boxsize=self.traj.box_size)
            if self.cation_ids.size
            else None
        )
        bonded_hydrogens = {}

        remaining = []
        for event_index in self._active_events:
            event = self.events[event_index]
            if self.frame_idx > event[0] + self.window:
                continue

            _, proton_id, donor_id, acceptor_id = event
            reference_sites = self.traj.coords[[donor_id, acceptor_id]]
            if self.frame_idx == event[0]:
                _, positions = hydrogen_tree.query(
                    reference_sites,
                    k=min(2, self.hydrogen_ids.size),
                )
                positions = np.asarray(positions)
                if positions.ndim == 1:
                    positions = positions[:, None]
                for site_index in range(2):
                    outer_hydrogen = next(
                        (
                            int(self.hydrogen_ids[position])
                            for position in positions[site_index]
                            if self.hydrogen_ids[position] != proton_id
                        ),
                        -1,
                    )
                    self.event_outer_hydrogens[event_index][site_index] = outer_hydrogen
                    if outer_hydrogen >= 0:
                        self.event_atom_ids[event_index].add(outer_hydrogen)

            oxygen_ids = {donor_id, acceptor_id}
            for positions in oxygen_tree.query_ball_point(reference_sites, self.oxygen_cutoff):
                oxygen_ids.update(int(self.oxygen_ids[position]) for position in positions)

            candidate_count = min(4, self.hydrogen_ids.size)
            for oxygen_id in oxygen_ids:
                if oxygen_id not in bonded_hydrogens:
                    _, positions = hydrogen_tree.query(self.traj.coords[oxygen_id], k=candidate_count)
                    bonded_hydrogens[oxygen_id] = [
                        int(self.hydrogen_ids[position])
                        for position in np.atleast_1d(positions)
                        if self.traj.are_connected(
                            self.traj.coords[oxygen_id],
                            self.traj.coords[self.hydrogen_ids[position]],
                            "O",
                            "H",
                        )
                    ]
                self.event_atom_ids[event_index].add(oxygen_id)
                self.event_atom_ids[event_index].update(bonded_hydrogens[oxygen_id])

            if cation_tree is not None:
                for positions in cation_tree.query_ball_point(reference_sites, self.cation_cutoff):
                    self.event_atom_ids[event_index].update(
                        int(self.cation_ids[position]) for position in positions
                    )

            self.event_atom_ids[event_index].add(proton_id)
            remaining.append(event_index)
        self._active_events = remaining

    def postprocess(self):
        console.info("Re-reading the event windows with fixed per-event atom selections.")
        event_atom_ids = []
        for event, outer_hydrogens, atom_ids in zip(
            self.events, self.event_outer_hydrogens, self.event_atom_ids
        ):
            _, proton_id, donor_id, acceptor_id = event
            priority = [proton_id, donor_id, outer_hydrogens[0], acceptor_id, outer_hydrogens[1]]
            ordered = []
            for atom_id in priority:
                if atom_id >= 0 and atom_id not in ordered:
                    ordered.append(atom_id)
            ordered.extend(
                sorted(
                    atom_ids.difference(ordered),
                    key=lambda atom_id: (self.traj.symbols[atom_id], atom_id),
                )
            )
            event_atom_ids.append(np.asarray(ordered, dtype=np.int32))
        event_symbols = [
            [f"{self.traj.symbols[atom_id]:<3s} " for atom_id in atom_ids]
            for atom_ids in event_atom_ids
        ]
        self.traj.rewind_to_first_frame()
        frame_index = 0
        while frame_index < self.auto_start_frame - 1:
            self.traj.read_frame()
            frame_index += 1

        next_event = 0
        active_events = []
        handles = {}
        origins = {}
        while frame_index < self.auto_end_frame:
            while (
                next_event < len(self.events)
                and self.events[next_event][0] - self.window <= frame_index
            ):
                filename = f"ptxyz_event{next_event + 1:04d}.xyz"
                path = resolve_output_path(filename, rotate=True)
                handles[next_event] = open(path, "w", encoding="utf-8")
                origins[next_event] = self.traj.coords[self.events[next_event][1]].copy()
                active_events.append(next_event)
                next_event += 1

            remaining = []
            for event_index in active_events:
                event_frame, proton_id, _, _ = self.events[event_index]
                if frame_index > event_frame + self.window:
                    handles.pop(event_index).close()
                    continue

                atom_ids = event_atom_ids[event_index]
                origin = self.traj.coords[proton_id] if self.recenter_each_frame else origins[event_index]
                local_coords = minimum_image(
                    self.traj.coords[atom_ids] - origin,
                    self.traj.box_size,
                )
                handle = handles[event_index]
                lines = [
                    f"{len(atom_ids)}\n",
                    f"PTXYZ event {event_index + 1}; transfer frame {event_frame + 1}; "
                    f"offset {frame_index - event_frame}\n",
                ]
                lines.extend(
                    prefix
                    + (
                        f"{coord[0]:15.8f} {coord[1]:15.8f} {coord[2]:15.8f}\n"
                    )
                    for prefix, coord in zip(event_symbols[event_index], local_coords)
                )
                handle.write("".join(lines))
                self._written_frames[event_index] += 1
                remaining.append(event_index)
            active_events = remaining

            if frame_index + 1 >= self.auto_end_frame:
                break
            self.traj.read_frame()
            frame_index += 1

        for handle in handles.values():
            handle.close()
        console.key_value("XYZ trajectories", len(self.events))
        console.key_value("Frames written", int(self._written_frames.sum()))
