from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from analyses.common.base_analysis import BaseAnalysis
from core.geometry import minimum_image, periodic_center
from io_support.console import console
from io_support.output_writer import selection_name, write_table


@dataclass(frozen=True)
class ChargeMSDConfig:
    proton_sites: dict[int, list[str]]
    acceptor_sites: dict[int, list[str]]
    neutral_proton_counts: dict[int, int]
    corr_depth: int = 1000
    frame_time_fs: float = 1.0
    write_charge_trajectories: bool = False

    def __post_init__(self):
        for name in ("proton_sites", "acceptor_sites"):
            sites = {
                int(index): [str(label) for label in labels]
                for index, labels in getattr(self, name).items()
            }
            if not sites or any(index < 0 or not labels for index, labels in sites.items()):
                raise ValueError(f"{name} requires nonnegative compound indices and nonempty labels.")
            object.__setattr__(self, name, sites)

        neutral = {int(index): int(count) for index, count in self.neutral_proton_counts.items()}
        if set(neutral) != set(self.acceptor_sites):
            raise ValueError("neutral_proton_counts must define every selected acceptor compound exactly once.")
        if any(count < 0 for count in neutral.values()):
            raise ValueError("neutral proton counts must be nonnegative.")
        if self.corr_depth < 1:
            raise ValueError("corr_depth must be at least 1.")
        if not np.isfinite(self.frame_time_fs) or self.frame_time_fs <= 0:
            raise ValueError("frame_time_fs must be finite and positive.")
        object.__setattr__(self, "neutral_proton_counts", neutral)


class ChargeMSDAnalysis(BaseAnalysis):
    """Mean-square displacement of positive and negative proton-count defects."""

    def setup(self):
        console.info("Charge MSD uses fixed acceptor contexts and disables per-frame molecule recognition.")
        console.warn(
            "Every selected proton is assigned to its nearest selected acceptor. "
            "Different acceptor atomic radii and free-floating protons are not supported yet."
        )
        super().setup()

    def prompt_config(self, provider=None):
        provider = self.get_input_provider(provider)
        proton_sites = {}
        for index, compound in self.compound_selection(
            role="proton",
            multi=True,
            prompt_text="Choose the compounds with transferable protons (comma-separated numbers): ",
            provider=provider,
        ):
            proton_sites[index] = self.atom_selection(role="proton", compound=compound, provider=provider)

        acceptor_sites = {}
        neutral_counts = {}
        for index, compound in self.compound_selection(
            role="acceptor",
            multi=True,
            prompt_text="Choose the compounds that may accept protons (comma-separated numbers): ",
            provider=provider,
        ):
            acceptor_sites[index] = self.atom_selection(role="acceptor", compound=compound, provider=provider)
            neutral_counts[index] = provider.ask_int(
                f"Number of bound protons in neutral {compound.formula}:",
                minval=0,
            )

        return ChargeMSDConfig(
            proton_sites=proton_sites,
            acceptor_sites=acceptor_sites,
            neutral_proton_counts=neutral_counts,
            corr_depth=provider.ask_int("Maximum MSD correlation depth (sampled frames):", 1000, minval=1),
            frame_time_fs=provider.ask_float("Time per trajectory frame (fs):", 1.0, minval=1e-12),
            write_charge_trajectories=provider.ask_bool("Write per-frame charge trajectories?", False),
        )

    def configure(self, config: ChargeMSDConfig):
        self.bind_config(config)
        self.allow_compound_update = False
        topology = self.traj.topology_frame

        proton_parts = []
        for index, labels in sorted(self.proton_sites.items()):
            compound, _ = self.resolve_compound_types([index])[0]
            selection = topology.resolve_selection(compound, labels)
            if not selection.local_indices:
                raise ValueError(f"No proton atoms matched {labels} in {compound.formula}.")
            proton_parts.append(topology.get_atom_ids_for_local_indices(compound, selection.local_indices))
        self.proton_indices = np.unique(np.concatenate(proton_parts)).astype(np.int32, copy=False)

        acceptor_parts = []
        acceptor_context_parts = []
        self.context_atom_ids = []
        self.context_labels = []
        neutral_counts = []
        for index, labels in sorted(self.acceptor_sites.items()):
            compound, _ = self.resolve_compound_types([index])[0]
            selection = topology.resolve_selection(compound, labels)
            if not selection.local_indices:
                raise ValueError(f"No acceptor atoms matched {labels} in {compound.formula}.")
            rows = topology.get_molecule_atom_ids(compound)
            for molecule_index, row in enumerate(rows):
                atom_ids = row[list(selection.local_indices)].astype(np.int32, copy=False)
                context_id = len(self.context_atom_ids)
                self.context_atom_ids.append(atom_ids)
                self.context_labels.append((compound.formula, molecule_index + 1))
                neutral_counts.append(self.neutral_proton_counts[index])
                acceptor_parts.append(atom_ids)
                acceptor_context_parts.append(np.full(len(atom_ids), context_id, dtype=np.int32))

        if not self.context_atom_ids:
            raise ValueError("No acceptor contexts were found for the selected compounds.")
        self.acceptor_indices = np.concatenate(acceptor_parts)
        self.acceptor_context_ids = np.concatenate(acceptor_context_parts)
        self.context_neutral_counts = np.asarray(neutral_counts, dtype=np.int32)
        if np.intersect1d(self.proton_indices, self.acceptor_indices).size:
            raise ValueError("Proton and acceptor selections must not contain the same atom.")

        self.next_charge_id = 1
        self.active_charge_contexts = {}
        self.charge_signs = {}
        self.charge_frames = defaultdict(list)
        self.charge_positions = defaultdict(list)
        self.charge_prev_wrapped = {}
        self.charge_records = [] if self.write_charge_trajectories else None
        self.mark_configured()

    def _match_charge_ids(self, sign, slots, context_positions, box):
        old_ids = sorted(cid for cid in self.active_charge_contexts if self.charge_signs[cid] == sign)
        remaining_slots = [int(context) for context in slots]
        assignments = {}
        unmatched_ids = []

        for cid in old_ids:
            context = self.active_charge_contexts[cid]
            if context in remaining_slots:
                assignments[cid] = context
                remaining_slots.remove(context)
            else:
                unmatched_ids.append(cid)

        if unmatched_ids and remaining_slots:
            slot_positions = context_positions[remaining_slots]
            cost = np.empty((len(unmatched_ids), len(remaining_slots)))
            for row, cid in enumerate(unmatched_ids):
                delta = minimum_image(slot_positions - self.charge_prev_wrapped[cid], box)
                cost[row] = np.einsum("ij,ij->i", delta, delta)
            rows, columns = linear_sum_assignment(cost)
            for row, column in zip(rows, columns):
                assignments[unmatched_ids[row]] = remaining_slots[column]
            matched_columns = set(columns.tolist())
            remaining_slots = [
                context for column, context in enumerate(remaining_slots) if column not in matched_columns
            ]

        for context in remaining_slots:
            cid = self.next_charge_id
            self.next_charge_id += 1
            self.charge_signs[cid] = sign
            assignments[cid] = context
        return assignments

    def process_frame(self):
        box = np.asarray(self.traj.box_size, dtype=float)
        if box.shape != (3,) or np.any(~np.isfinite(box)) or np.any(box <= 0):
            raise ValueError("Charge MSD requires positive finite orthorhombic box lengths.")
        coords = self.traj.coords
        tree = cKDTree(np.mod(coords[self.acceptor_indices], box), boxsize=box)
        _, nearest = tree.query(np.mod(coords[self.proton_indices], box), k=1)
        proton_counts = np.bincount(
            self.acceptor_context_ids[np.asarray(nearest, dtype=np.intp)],
            minlength=len(self.context_atom_ids),
        )
        charge_states = proton_counts - self.context_neutral_counts
        context_positions = np.array([
            periodic_center(coords[atom_ids], box) for atom_ids in self.context_atom_ids
        ])

        contexts = np.arange(len(charge_states), dtype=np.int32)
        positive_slots = np.repeat(contexts, np.clip(charge_states, 0, None))
        negative_slots = np.repeat(contexts, np.clip(-charge_states, 0, None))
        active = self._match_charge_ids(+1, positive_slots, context_positions, box)
        active.update(self._match_charge_ids(-1, negative_slots, context_positions, box))

        ended_ids = set(self.active_charge_contexts) - set(active)
        for cid in ended_ids:
            self.charge_prev_wrapped.pop(cid, None)

        for cid, context in sorted(active.items()):
            wrapped = context_positions[context]
            if cid in self.charge_prev_wrapped:
                unwrapped = self.charge_positions[cid][-1] + minimum_image(
                    wrapped - self.charge_prev_wrapped[cid], box
                )
            else:
                unwrapped = wrapped.copy()
            self.charge_prev_wrapped[cid] = wrapped.copy()
            self.charge_frames[cid].append(self.processed_frames)
            self.charge_positions[cid].append(unwrapped)
            if self.charge_records is not None:
                formula, molecule = self.context_labels[context]
                self.charge_records.append((
                    cid, self.frame_idx + 1, self.charge_signs[cid], formula, molecule, *unwrapped,
                ))
        self.active_charge_contexts = active

    def postprocess(self):
        if self.processed_frames <= 0:
            console.warn("No frames were processed.")
            return

        selection = selection_name(
            ("a", self.selection_entries(self.acceptor_sites)),
            ("p", self.selection_entries(self.proton_sites)),
        )
        if self.charge_records is not None:
            trajectory_filename = write_table(
                f"cmsd_traj_{selection}.csv",
                headers=[
                    "charge_id", "frame", "sign", "compound", "molecule",
                    "x_unwrapped/Angstrom", "y_unwrapped/Angstrom", "z_unwrapped/Angstrom",
                ],
                data=self.charge_records,
            )
            console.success(f"Saved charge trajectories to {trajectory_filename.name}")

        max_lag = min(self.corr_depth, self.processed_frames - 1)
        sums = {+1: np.zeros(max_lag + 1), -1: np.zeros(max_lag + 1)}
        counts = {+1: np.zeros(max_lag + 1, dtype=np.int64), -1: np.zeros(max_lag + 1, dtype=np.int64)}
        for cid, positions in self.charge_positions.items():
            sign = self.charge_signs[cid]
            positions = np.asarray(positions)
            frames = np.asarray(self.charge_frames[cid])
            for lag in range(min(max_lag, len(positions) - 1) + 1):
                valid = frames[lag:] - frames[:len(frames) - lag] == lag
                if not np.any(valid):
                    continue
                displacement = positions[lag:] - positions[:len(positions) - lag]
                squared = np.einsum("ij,ij->i", displacement[valid], displacement[valid])
                sums[sign][lag] += squared.sum()
                counts[sign][lag] += len(squared)

        msd = {}
        for sign in (+1, -1):
            msd[sign] = np.full(max_lag + 1, np.nan)
            valid = counts[sign] > 0
            msd[sign][valid] = sums[sign][valid] / counts[sign][valid]

        timestep_ps = self.frame_time_fs * self.frame_stride / 1000.0
        rows = (
            (lag * timestep_ps, msd[+1][lag], msd[-1][lag], counts[+1][lag], counts[-1][lag])
            for lag in range(max_lag + 1)
        )
        msd_filename = write_table(
            f"cmsd_{selection}.csv",
            headers=[
                "tau/ps", "MSD_positive/Angstrom^2", "MSD_negative/Angstrom^2",
                "samples_positive", "samples_negative",
            ],
            data=rows,
        )
        console.key_value("Positive charge trajectories", sum(sign == 1 for sign in self.charge_signs.values()))
        console.key_value("Negative charge trajectories", sum(sign == -1 for sign in self.charge_signs.values()))
        console.success(f"Saved charge MSD to {msd_filename.name}")
