from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from analyses.common.base_analysis import BaseAnalysis, FrameLoopConfig
from analyses.common.transfer_events import read_transfer_events
from core.atomic_properties import elem_color, elem_number, elem_vdW
from core.geometry import minimum_image
from io_support.console import console
from io_support.output_writer import compound_tokens, selection_name, resolve_output_path, write_table
from io_support.plot_script_writer import write_2d_plot_script


_ANGSTROM_PER_BOHR = 0.529177210903
_CORNERS = np.array([(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=bool)
@dataclass(frozen=True)
class TransferPSDFConfig:
    event_file: str
    start_offset: int
    end_offset: int
    observed_sites: dict[int, list[str]]
    half_width: float = 5.0
    resolution: int = 101
    radial_correction: bool = True
    cone_correction: bool = True

    def __post_init__(self):
        _validate_config(self.event_file, self.start_offset, self.end_offset, self.half_width, self.resolution)
        if not self.observed_sites or any(index < 0 or not labels for index, labels in self.observed_sites.items()):
            raise ValueError("observed_sites requires nonnegative compound indices and nonempty labels.")


@dataclass(frozen=True)
class TransferSDFConfig:
    event_file: str
    start_offset: int
    end_offset: int
    half_width: float = 5.0
    resolution: int = 100
    cut_plane: bool = False
    reference_oh_cutoff: float = 1.3
    reference_side: str = "donor"

    def __post_init__(self):
        _validate_config(self.event_file, self.start_offset, self.end_offset, self.half_width, self.resolution)
        if not np.isfinite(self.reference_oh_cutoff) or self.reference_oh_cutoff <= 0:
            raise ValueError("reference_oh_cutoff must be finite and positive.")
        if self.reference_side not in ("donor", "acceptor"):
            raise ValueError("reference_side must be 'donor' or 'acceptor'.")


def _validate_config(event_file, start_offset, end_offset, half_width, resolution):
    if not str(event_file).strip():
        raise ValueError("event_file must not be empty.")
    if start_offset > end_offset:
        raise ValueError("start_offset must be <= end_offset.")
    if not np.isfinite(half_width) or half_width <= 0:
        raise ValueError("half_width must be finite and positive.")
    if resolution < 2:
        raise ValueError("resolution must be at least 2.")


class _TransferWindowAnalysis(BaseAnalysis):
    """Event loading and frame scheduling shared by the temporary SDF variants."""

    def setup(self):
        console.info("This temporary analysis assumes a static topology matching the PCCF event list.")
        console.info("All offsets in each transfer window are pooled into one event-centered data set.")
        super().setup()

    def _prompt_common(self, provider):
        event_file, start_offset, end_offset = self._prompt_window(provider)
        observed_sites = {
            index: self.atom_selection(role="observed", compound=compound, provider=provider)
            for index, compound in self.compound_selection(role="observed", multi=True, provider=provider)
        }
        return event_file, start_offset, end_offset, observed_sites

    def _prompt_window(self, provider):
        event_file = provider.ask_str(
            "Enter the path to the proton transfer event list: ",
        ).strip()
        start_offset = provider.ask_int("First frame offset relative to each transfer event: ", -50)
        end_offset = provider.ask_int("Last frame offset relative to each transfer event: ", 50)
        return event_file, start_offset, end_offset

    def _configure_common(self, event_file, start_offset, end_offset, observed_sites, shape):
        self._configure_window(event_file, start_offset, end_offset)
        topology = self.traj.topology_frame
        tokens = compound_tokens(self.get_compound_types())
        self.groups = []
        for index, labels in observed_sites.items():
            (compound, key), = self.resolve_compound_types([index])
            selection = topology.resolve_selection(compound, labels)
            if not selection.local_indices:
                raise ValueError(f"No observed atoms matched {labels} in {compound.formula}.")
            self.groups.append({
                "key": key,
                "formula": compound.formula,
                "labels": list(labels),
                "selection": selection_name(("o", [(tokens[key], labels)])),
                "atom_ids": topology.get_atom_ids_for_local_indices(compound, selection.local_indices),
                "counts": np.zeros(shape, dtype=np.float64),
                "exposure": 0.0,
            })

    def _configure_window(self, event_file, start_offset, end_offset):
        self.allow_compound_update = False
        self.event_file = event_file
        self.start_offset = start_offset
        self.end_offset = end_offset
        self.window_label = f"t{start_offset}to{end_offset}"
        self.transfer_events = read_transfer_events(event_file, self.traj.topology_frame)
        if any(self.traj.symbols[p] != "H" or self.traj.symbols[d] != "O" or self.traj.symbols[a] != "O"
               for _, p, d, a in self.transfer_events):
            raise ValueError("Transfer-window SDF currently requires H transfers between oxygen sites.")
        if not self.transfer_events:
            raise ValueError("No transfer events were found in the given event list.")
        first_frame = self.transfer_events[0][0] + 1
        last_frame = self.transfer_events[-1][0] + 1
        self.auto_start_frame = max(1, first_frame + start_offset)
        self.auto_end_frame = last_frame + end_offset
        if self.auto_end_frame < 1:
            raise ValueError("The requested event windows lie before the first trajectory frame.")
        self._next_event_index = 0
        self._active_events = []
        self.valid_contexts = 0
        self.skipped_contexts = 0
        self.warned_extent = False
        console.key_value("Loaded transfer events", len(self.transfer_events))
        console.key_value("Frame offsets", f"{start_offset} .. {end_offset}")

    def prompt_frame_loop_config(self, provider=None):
        console.info(f"Processing frames {self.auto_start_frame} to {self.auto_end_frame} to cover the event windows.")
        return FrameLoopConfig(
            start_frame=self.auto_start_frame,
            nframes=self.auto_end_frame - self.auto_start_frame + 1,
            frame_stride=1,
            update_compounds=False,
        )

    def configure_frame_loop(self, frame_loop):
        if frame_loop.frame_stride != 1:
            raise ValueError("Transfer-window SDF requires frame_stride = 1.")
        return super().configure_frame_loop(FrameLoopConfig(
            start_frame=frame_loop.start_frame,
            nframes=frame_loop.nframes,
            frame_stride=1,
            update_compounds=False,
        ))

    def _current_events(self):
        while (
            self._next_event_index < len(self.transfer_events)
            and self.transfer_events[self._next_event_index][0] + self.start_offset <= self.frame_idx
        ):
            self._active_events.append(self.transfer_events[self._next_event_index])
            self._next_event_index += 1
        self._active_events = [
            event for event in self._active_events if event[0] + self.end_offset >= self.frame_idx
        ]
        return self._active_events

    def _frame_groups(self, coords, box):
        return [
            (group, cKDTree(np.mod(coords[group["atom_ids"]], box), boxsize=box))
            for group in self.groups if len(group["atom_ids"])
        ]


class TransferPSDFAnalysis(_TransferWindowAnalysis):
    """Temporary pseudo-SDF around a midpoint-centered donor-to-acceptor axis."""

    def prompt_config(self, provider=None):
        provider = self.get_input_provider(provider)
        event_file, start_offset, end_offset, observed_sites = self._prompt_common(provider)
        box = np.asarray(self.traj.box_size, dtype=float)
        half_width = provider.ask_float(
            "Pseudo-SDF extent R (Angstrom):", min(10.0, float(np.min(box)) / (2 * np.sqrt(2))), minval=1e-12,
        )
        resolution = provider.ask_int("Grid cells per axis:", 101, minval=2)
        radial_correction = provider.ask_bool("Apply radial correction?", True)
        cone_correction = provider.ask_bool("Apply cone correction?", True)
        return TransferPSDFConfig(
            event_file, start_offset, end_offset, observed_sites,
            half_width, resolution, radial_correction, cone_correction,
        )

    def configure(self, config):
        self.bind_config(config)
        self._configure_common(
            self.event_file, self.start_offset, self.end_offset,
            self.observed_sites, (self.resolution, self.resolution),
        )
        self.width = 2 * self.half_width / self.resolution
        self.transferred_group = {
            "formula": "transferred proton",
            "labels": ["H"],
            "selection": "Htr",
            "counts": np.zeros((self.resolution, self.resolution), dtype=np.float64),
        }
        self.outer_h_group = {
            "formula": "H3O2 outer hydrogens",
            "labels": ["H"],
            "selection": "Hout",
            "counts": np.zeros((self.resolution, self.resolution), dtype=np.float64),
        }
        self.hydrogen_ids = np.flatnonzero(np.asarray(self.traj.symbols) == "H").astype(np.int32)
        if len(self.hydrogen_ids) < 3:
            raise ValueError("Transfer-window pseudo-SDF requires at least three hydrogen atoms.")
        self.donor_distance_sum = 0.0
        self.acceptor_distance_sum = 0.0
        console.key_value("Pseudo-SDF grid width (Angstrom)", f"{self.width:.6g}")
        console.key_value("Pseudo-SDF grid memory (MiB)", f"{(len(self.groups) + 2) * self.resolution**2 * 8 / 2**20:.1f}")
        self.mark_configured()

    def process_frame(self):
        events = self._current_events()
        if not events:
            return
        coords = self.traj.coords
        box = np.asarray(self.traj.box_size, dtype=float)
        if np.any(~np.isfinite(box)) or np.any(box <= 0):
            raise ValueError("Transfer-window pseudo-SDF requires positive finite orthorhombic box lengths.")
        if not self.warned_extent and np.sqrt(2) * self.half_width > np.min(box) / 2 + 1e-10:
            console.warn("The pseudo-SDF region may extend beyond minimum-image coverage; outer bins can be undersampled.")
            self.warned_extent = True
        observed = self._frame_groups(coords, box)
        hydrogen_tree = cKDTree(np.mod(coords[self.hydrogen_ids], box), boxsize=box)
        sites = np.array([site for event in events for site in event[2:]], dtype=np.int32)
        distances, nearest = hydrogen_tree.query(np.mod(coords[sites], box), k=3)
        candidates = self.hydrogen_ids[np.asarray(nearest)]
        half_cell = self.width / 2
        radius = np.sqrt(2) * self.half_width

        for event_index, (_, proton, donor, acceptor) in enumerate(events):
            axis = minimum_image(coords[acceptor] - coords[donor], box)
            axis_length = np.linalg.norm(axis)
            if axis_length < 1e-10:
                self.skipped_contexts += 1
                continue
            origin = coords[donor] + 0.5 * axis
            axis /= axis_length
            self.valid_contexts += 1
            self.donor_distance_sum += np.linalg.norm(minimum_image(coords[donor] - origin, box))
            self.acceptor_distance_sum += np.linalg.norm(minimum_image(coords[acceptor] - origin, box))

            donor_candidates = [
                (distance, int(atom)) for distance, atom in zip(distances[2 * event_index], candidates[2 * event_index])
                if atom != proton
            ]
            acceptor_candidates = [
                (distance, int(atom))
                for distance, atom in zip(distances[2 * event_index + 1], candidates[2 * event_index + 1])
                if atom != proton
            ]
            pairs = [
                (donor_distance + acceptor_distance, donor_h, acceptor_h)
                for donor_distance, donor_h in donor_candidates
                for acceptor_distance, acceptor_h in acceptor_candidates
                if donor_h != acceptor_h
            ]
            outer_h = np.array(min(pairs)[1:], dtype=np.intp) if pairs else np.empty(0, dtype=np.intp)
            event_groups = [
                (self.transferred_group, np.array([proton], dtype=np.intp)),
                (self.outer_h_group, outer_h),
            ]
            excluded = np.concatenate((np.array((proton, donor, acceptor), dtype=np.intp), outer_h))
            for group, tree in observed:
                selected = group["atom_ids"][tree.query_ball_point(np.mod(origin, box), radius)]
                selected = selected[~np.isin(selected, excluded)]
                event_groups.append((group, selected))

            for group, selected in event_groups:
                if not len(selected):
                    continue
                displacement = minimum_image(coords[selected] - origin, box)
                z = displacement @ axis
                radial = np.linalg.norm(displacement - z[:, None] * axis, axis=1)
                distance = np.linalg.norm(displacement, axis=1)
                weight = np.ones(len(selected))
                effective_distance = np.maximum(distance, half_cell)
                if self.radial_correction:
                    weight /= effective_distance
                if self.cone_correction:
                    sine = np.divide(radial, distance, out=np.zeros_like(radial), where=distance > 0)
                    weight /= np.maximum(sine, np.minimum(1.0, half_cell / effective_distance))

                x = np.concatenate((radial, -radial))
                y = np.tile(z, 2)
                weight = np.tile(weight, 2)
                inside = (np.abs(x) <= self.half_width) & (np.abs(y) <= self.half_width)
                position = (np.column_stack((y[inside], x[inside])) + self.half_width) / self.width - 0.5
                if not len(position):
                    continue
                lower = np.floor(position).astype(np.intp)
                fraction = position - lower
                upper = np.clip(lower + 1, 0, self.resolution - 1)
                lower = np.clip(lower, 0, self.resolution - 1)
                weight = weight[inside]
                np.add.at(group["counts"], (lower[:, 0], lower[:, 1]), weight * (1 - fraction[:, 0]) * (1 - fraction[:, 1]))
                np.add.at(group["counts"], (lower[:, 0], upper[:, 1]), weight * (1 - fraction[:, 0]) * fraction[:, 1])
                np.add.at(group["counts"], (upper[:, 0], lower[:, 1]), weight * fraction[:, 0] * (1 - fraction[:, 1]))
                np.add.at(group["counts"], (upper[:, 0], upper[:, 1]), weight * fraction[:, 0] * fraction[:, 1])

    def postprocess(self):
        console.key_value("Valid transfer-axis pseudo-SDF contexts", self.valid_contexts)
        console.key_value("Skipped degenerate references", self.skipped_contexts)
        if not self.valid_contexts:
            return
        centers = -self.half_width + (np.arange(self.resolution) + 0.5) * self.width
        donor_distance = self.donor_distance_sum / self.valid_contexts
        acceptor_distance = self.acceptor_distance_sum / self.valid_contexts
        for group in [self.transferred_group, self.outer_h_group, *self.groups]:
            total_weight = group["counts"].sum()
            if total_weight <= 0:
                console.warn(f"No transfer-axis pseudo-SDF samples were retained for {group['formula']}.")
                continue
            selection = group["selection"]
            denominator = 2 * np.pi if self.radial_correction and self.cone_correction else 1.0
            scale = total_weight / (denominator * self.valid_contexts * self.width**2)
            unit = "Angstrom^-3" if self.radial_correction else "Angstrom^-2"
            console.key_value(f"pSDF intensity scale for {selection}", f"{scale:.8g} {unit}")
            probability = group["counts"] / total_weight
            path = resolve_output_path(
                f"ptpsdf_{self.window_label}_{selection}.csv",
                companions=("plot_{}.py",), reserved=("{}.png", "{}_scale.png"),
            )
            write_table(
                path, prepared=True,
                headers=["r_perp/Angstrom", "z/Angstrom", "probability"],
                data=((r, z, probability[i, j]) for i, z in enumerate(centers) for j, r in enumerate(centers)),
            )
            console.success(f"Saved transfer-axis pseudo-SDF to {path.name}")
            stem = path.stem
            script = write_2d_plot_script(
                path.with_name(f"plot_{stem}.py"),
                DATA_FILE=path.name,
                OUTPUT_FILE=f"{stem}.png",
                TITLE=f"O-H-O transfer axis: {group['formula']} {', '.join(group['labels'])}",
                X_TITLE="r_perp / Angstrom",
                Y_TITLE="z / Angstrom",
                VALUE_TITLE="Probability",
                X_MIN=-self.half_width,
                X_MAX=self.half_width,
                Y_MIN=-self.half_width,
                Y_MAX=self.half_width,
                SIGMA_X=self.width,
                SIGMA_Y=self.width,
                SMOOTHING_MODE="both",
                REBIN_X=4,
                REBIN_Y=4,
                UPSAMPLE_FACTOR=16,
                REFERENCE_RADIUS_SCALE=0.3,
                REFERENCE_ATOMS=[
                    (0.0, -donor_distance, elem_color["O"], elem_vdW["O"]),
                    (0.0, 0.0, elem_color["H"], elem_vdW["H"]),
                    (0.0, acceptor_distance, elem_color["O"], elem_vdW["O"]),
                ],
                REFERENCE_BONDS=[(0, 1), (1, 2)],
            )
            console.success(f"Saved plotting script to {script}")


class TransferSDFAnalysis(_TransferWindowAnalysis):
    """Temporary 3D SDF around the donor-acceptor oxygen pair of a transfer event."""

    def prompt_config(self, provider=None):
        provider = self.get_input_provider(provider)
        event_file, start_offset, end_offset = self._prompt_window(provider)
        reference_side = provider.ask_choice(
            "Use the donor or acceptor H-O...O as reference structure?", ("donor", "acceptor"), "donor",
        )
        box = np.asarray(self.traj.box_size, dtype=float)
        half_width = provider.ask_float(
            "SDF extent R (Angstrom):", min(10.0, float(np.min(box)) / (2 * np.sqrt(3))), minval=1e-12,
        )
        resolution = provider.ask_int("Grid cells per axis:", 100, minval=2)
        cut_plane = provider.ask_bool("Write the XY cut at z = 0?", False)
        reference_oh_cutoff = provider.ask_float(
            "Maximum outer O-H distance for valid donor and acceptor sites (Angstrom):", 1.3, minval=1e-12,
        )
        return TransferSDFConfig(
            event_file, start_offset, end_offset, half_width, resolution, cut_plane,
            reference_oh_cutoff, reference_side,
        )

    def configure(self, config):
        self.bind_config(config)
        self._configure_window(self.event_file, self.start_offset, self.end_offset)
        symbols = np.asarray(self.traj.symbols)
        self.hydrogen_ids = np.flatnonzero(symbols == "H").astype(np.int32)
        if len(self.hydrogen_ids) < 3:
            raise ValueError("Transfer-window SDF requires at least three hydrogen atoms.")
        self.oxygen_ids = np.flatnonzero(symbols == "O").astype(np.int32)
        self.potassium_ids = np.flatnonzero(symbols == "K").astype(np.int32)
        if not len(self.potassium_ids):
            console.warn("No potassium atoms were found; the potassium SDF will be zero.")
        self.opposite_h_field = "acceptor-H" if self.reference_side == "donor" else "donor-H"
        self.fields = {
            "transferred-H": np.zeros((self.resolution,) * 3, dtype=np.float64),
            self.opposite_h_field: np.zeros((self.resolution,) * 3, dtype=np.float64),
            "K": np.zeros((self.resolution,) * 3, dtype=np.float64),
            "O": np.zeros((self.resolution,) * 3, dtype=np.float64),
            "H": np.zeros((self.resolution,) * 3, dtype=np.float64),
        }
        self.reference_coords = None
        self.reference_stat_sum = np.zeros(3, dtype=np.float64)
        self.reference_stat_sq_sum = np.zeros(3, dtype=np.float64)
        width = 2 * self.half_width / self.resolution
        console.key_value("SDF voxel width (Angstrom)", f"{width:.6g}")
        console.key_value("SDF grid memory (MiB)", f"{len(self.fields) * self.resolution**3 * 8 / 2**20:.1f}")
        self.mark_configured()

    def process_frame(self):
        events = self._current_events()
        if not events:
            return
        coords = self.traj.coords
        box = np.asarray(self.traj.box_size, dtype=float)
        if np.any(~np.isfinite(box)) or np.any(box <= 0):
            raise ValueError("Transfer-window SDF requires positive finite orthorhombic box lengths.")
        if not self.warned_extent and np.sqrt(3) * self.half_width > np.min(box) / 2 + 1e-10:
            console.warn("The SDF region may extend beyond minimum-image coverage; outer bins can be undersampled.")
            self.warned_extent = True
        hydrogen_tree = cKDTree(np.mod(coords[self.hydrogen_ids], box), boxsize=box)
        sites = np.array([site for event in events for site in event[2:]], dtype=np.int32)
        _, nearest = hydrogen_tree.query(np.mod(coords[sites], box), k=2)
        candidates = self.hydrogen_ids[np.asarray(nearest)]
        oxygen_tree = cKDTree(np.mod(coords[self.oxygen_ids], box), boxsize=box)
        potassium_tree = (
            cKDTree(np.mod(coords[self.potassium_ids], box), boxsize=box)
            if len(self.potassium_ids) else None
        )
        width = 2 * self.half_width / self.resolution
        radius = np.sqrt(3) * self.half_width

        for event_index, (_, proton, donor, acceptor) in enumerate(events):
            donor_h = candidates[2 * event_index]
            donor_h = donor_h[donor_h != proton]
            acceptor_h = candidates[2 * event_index + 1]
            acceptor_h = acceptor_h[acceptor_h != proton]
            if not len(donor_h) or not len(acceptor_h) or donor_h[0] == acceptor_h[0]:
                self.skipped_contexts += 1
                continue
            donor_h = int(donor_h[0])
            acceptor_h = int(acceptor_h[0])
            donor_to_acceptor = minimum_image(coords[acceptor] - coords[donor], box)
            oo_distance = np.linalg.norm(donor_to_acceptor)
            donor_bond = minimum_image(coords[donor_h] - coords[donor], box)
            acceptor_bond = minimum_image(coords[acceptor_h] - coords[acceptor], box)
            donor_bond_length = np.linalg.norm(donor_bond)
            acceptor_bond_length = np.linalg.norm(acceptor_bond)
            if (
                oo_distance < 1e-10
                or donor_bond_length < 1e-10
                or acceptor_bond_length < 1e-10
                or donor_bond_length > self.reference_oh_cutoff
                or acceptor_bond_length > self.reference_oh_cutoff
            ):
                self.skipped_contexts += 1
                continue
            if self.reference_side == "donor":
                reference_o = donor
                reference_to_other = donor_to_acceptor
                reference_bond = donor_bond
                reference_bond_length = donor_bond_length
                other_h = acceptor_h
            else:
                reference_o = acceptor
                reference_to_other = -donor_to_acceptor
                reference_bond = acceptor_bond
                reference_bond_length = acceptor_bond_length
                other_h = donor_h
            origin = coords[reference_o] + 0.5 * reference_to_other
            axis = reference_to_other / oo_distance
            transverse = reference_bond - np.dot(reference_bond, axis) * axis
            transverse_length = np.linalg.norm(transverse)
            if transverse_length <= 1e-8 * reference_bond_length:
                self.skipped_contexts += 1
                continue
            transverse /= transverse_length
            axes = np.column_stack((axis, transverse, np.cross(axis, transverse)))
            reference_angle = np.arccos(np.clip(np.dot(reference_bond, axis) / reference_bond_length, -1, 1))
            reference_stats = np.array((reference_bond_length, oo_distance, reference_angle))
            self.reference_stat_sum += reference_stats
            self.reference_stat_sq_sum += reference_stats**2
            self.valid_contexts += 1

            potassium = (
                self.potassium_ids[potassium_tree.query_ball_point(np.mod(origin, box), radius)]
                if potassium_tree is not None else np.empty(0, dtype=np.int32)
            )
            oxygen = self.oxygen_ids[oxygen_tree.query_ball_point(np.mod(origin, box), radius)]
            oxygen = oxygen[~np.isin(oxygen, (donor, acceptor))]
            hydrogen = self.hydrogen_ids[hydrogen_tree.query_ball_point(np.mod(origin, box), radius)]
            hydrogen = hydrogen[~np.isin(hydrogen, (donor_h, proton, acceptor_h))]
            for name, selected in (
                ("transferred-H", np.array((proton,), dtype=np.int32)),
                (self.opposite_h_field, np.array((other_h,), dtype=np.int32)),
                ("K", potassium),
                ("O", oxygen),
                ("H", hydrogen),
            ):
                if not len(selected):
                    continue
                local = minimum_image(coords[selected] - origin, box) @ axes
                local = local[np.all(np.abs(local) <= self.half_width, axis=1)]
                if not len(local):
                    continue
                position = (local + self.half_width) / width - 0.5
                lower = np.floor(position).astype(np.intp)
                fraction = position - lower
                upper = np.clip(lower + 1, 0, self.resolution - 1)
                lower = np.clip(lower, 0, self.resolution - 1)
                indices = np.where(_CORNERS[None, :, :], upper[:, None, :], lower[:, None, :])
                weights = np.prod(
                    np.where(_CORNERS[None, :, :], fraction[:, None, :], 1 - fraction[:, None, :]), axis=2
                )
                flat = (indices[:, :, 0] * self.resolution + indices[:, :, 1]) * self.resolution + indices[:, :, 2]
                np.add.at(self.fields[name].ravel(), flat.ravel(), weights.ravel())

    def postprocess(self):
        console.key_value("Valid donor-acceptor SDF contexts", self.valid_contexts)
        console.key_value("Skipped invalid references", self.skipped_contexts)
        if not self.valid_contexts:
            return
        width = 2 * self.half_width / self.resolution
        centers = -self.half_width + (np.arange(self.resolution) + 0.5) * width
        means = self.reference_stat_sum / self.valid_contexts
        stds = np.sqrt(np.maximum(self.reference_stat_sq_sum / self.valid_contexts - means**2, 0))
        reference_oh, oo_distance, reference_angle = means
        self.reference_coords = np.array((
            (
                -0.5 * oo_distance + reference_oh * np.cos(reference_angle),
                reference_oh * np.sin(reference_angle),
                0.0,
            ),
            (-0.5 * oo_distance, 0.0, 0.0),
            (0.5 * oo_distance, 0.0, 0.0),
        ))
        self.reference_coords[np.abs(self.reference_coords) < 1e-12] = 0.0
        reference = self.reference_coords / _ANGSTROM_PER_BOHR
        stat_names = (
            f"{self.reference_side}_outer_O-H_distance",
            "reference-other_O-O_distance",
            f"{self.reference_side}_H-O-O_angle",
        )
        stat_means = np.array((reference_oh, oo_distance, np.degrees(reference_angle)))
        stat_stds = np.array((stds[0], stds[1], np.degrees(stds[2])))
        stat_units = ("Angstrom", "Angstrom", "degree")
        reference_path = resolve_output_path(f"ptsdf_ref_{self.window_label}.csv", companions=("{}.xyz",))
        write_table(
            reference_path, prepared=True,
            headers=["quantity", "mean", "std", "unit"],
            data=zip(stat_names, stat_means, stat_stds, stat_units),
        )
        console.success(f"Saved {self.reference_side} H-O...O reference statistics to {reference_path.name}")
        xyz_path = reference_path.with_suffix(".xyz")
        with xyz_path.open("w", encoding="ascii") as stream:
            stream.write("3\n")
            stream.write(
                f"Ensemble-mean {self.reference_side} H-O...O reference from {self.valid_contexts} contexts\n"
            )
            for element, point in zip(("H", "O", "O"), self.reference_coords):
                stream.write(f"{element:2s} {point[0]:13.8f} {point[1]:13.8f} {point[2]:13.8f}\n")
        console.success(f"Saved {self.reference_side} H-O...O reference structure to {xyz_path}")

        for name, counts in self.fields.items():
            field = counts / (self.valid_contexts * width**3)
            field_name = {"transferred-H": "Htr", "acceptor-H": "Ha", "donor-H": "Hd"}.get(name, name)
            path = resolve_output_path(
                f"{self.window_label}_{field_name}.cube", prefix="ptsdf_",
                companions=("ptsdf_cut_{}.csv",) if self.cut_plane else (),
            )
            with path.open("w", encoding="ascii") as stream:
                stream.write("Dyana transfer-window spatial distribution function\n")
                stream.write(
                    f"{name} around an ensemble-mean {self.reference_side} H-O...O reference; "
                    "number density (Angstrom^-3); grid coordinates in bohr\n"
                )
                start = centers[0] / _ANGSTROM_PER_BOHR
                stream.write(f"{3:5d} {start:13.6f} {start:13.6f} {start:13.6f}\n")
                for axis_index in range(3):
                    vector = np.zeros(3)
                    vector[axis_index] = width / _ANGSTROM_PER_BOHR
                    stream.write(f"{self.resolution:5d} {vector[0]:13.6f} {vector[1]:13.6f} {vector[2]:13.6f}\n")
                for element, point in zip(("H", "O", "O"), reference):
                    stream.write(
                        f"{elem_number[element]:5d} {0.0:13.6f} {point[0]:13.6f} {point[1]:13.6f} {point[2]:13.6f}\n"
                    )
                values = field.ravel()
                for start_index in range(0, len(values), 6):
                    stream.write(" ".join(f"{value:.8e}" for value in values[start_index:start_index + 6]) + "\n")
            console.success(f"Saved {name} transfer-window SDF to {path}")

            if self.cut_plane:
                middle = self.resolution // 2
                cut = field[:, :, middle] if self.resolution % 2 else (
                    field[:, :, middle - 1] + field[:, :, middle]
                ) / 2
                cut_name = write_table(
                    path.with_name(f"ptsdf_cut_{path.stem.removeprefix('ptsdf_')}.csv"), prepared=True,
                    headers=["x/Angstrom", "y/Angstrom", "density/Angstrom^-3"],
                    data=((x, y, cut[i, j]) for j, y in enumerate(centers) for i, x in enumerate(centers)),
                )
                console.success(f"Saved {name} transfer-window SDF XY cut to {cut_name.name}")
