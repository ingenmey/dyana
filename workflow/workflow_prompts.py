from __future__ import annotations

from contextlib import contextmanager

import numpy as np

from core.trajectory_loader import load_trajectory
from io_support.console import console
from io_support.input_providers import InteractiveInputProvider
from io_support.output_writer import resolve_output_path
from workflow.prepared_setup import (
    build_prepared_setup,
    load_prepared_setup,
    save_prepared_setup,
    validate_prepared_setup,
)


def draw_compound_graph(compound_type, compound_id_for_output: int):
    """Render one compound-type graph to a PDF file."""
    import matplotlib.pyplot as plt
    import networkx as nx

    from core.atomic_properties import elem_color, elem_vdW

    graph = nx.Graph()
    for label in compound_type.canonical_labels:
        graph.add_node(label)
    for local_a, local_b in compound_type.local_bonds:
        graph.add_edge(compound_type.canonical_labels[local_a], compound_type.canonical_labels[local_b])

    node_sizes = [
        elem_vdW.get(element, 1.0) * 2000
        for element in compound_type.local_elements
    ]
    node_colors = [
        elem_color.get(element, "lightgray")
        for element in compound_type.local_elements
    ]

    pos = nx.spring_layout(graph, k=0.2, iterations=300)
    labels = {node: node for node in graph.nodes()}

    nx.draw(
        graph,
        pos,
        labels=labels,
        with_labels=True,
        node_size=node_sizes,
        node_color=node_colors,
        font_size=16,
        font_weight="bold",
        width=2.0,
    )

    try:
        path = resolve_output_path(f"compound{compound_id_for_output}.pdf", rotate=True)
        plt.savefig(path, format="pdf")
    finally:
        plt.close()


class WorkflowPrompts:
    """Interactive workflow for preparing trajectory and topology state."""

    def __init__(self, input_provider=None):
        self.input_provider = input_provider or InteractiveInputProvider()

    def prepare_trajectory(self, traj_file, traj_format, *, save_prepared_setup_path=None, fin=None):
        console.section("Topology Setup")
        cell_vectors = np.zeros(3)
        if traj_format == "xyz":
            for i, axis in enumerate("XYZ"):
                cell_vectors[i] = self.input_provider.ask_float(
                    f"Enter cell vector length in {axis} dimension (in Angstrom): ", minval=0.0
                )
        with self._open_trajectory(traj_file, traj_format, cell_vectors, fin) as traj:
            console.plain("")
            self._print_box(traj)
            console.plain("")
            self.process_compounds(traj)
            if save_prepared_setup_path is not None:
                prepared_setup = build_prepared_setup(traj, traj_file, traj_format, cell_vectors)
                save_prepared_setup(save_prepared_setup_path, prepared_setup)
                console.success(f"Saved prepared setup to {save_prepared_setup_path}")
        return traj

    def prepare_trajectory_from_setup(self, traj_file, prepared_setup_path, *, fin=None):
        console.section("Topology Setup")
        console.info(f"Loading prepared setup from {prepared_setup_path}")
        prepared_setup = load_prepared_setup(prepared_setup_path)
        recipe = prepared_setup["recipe"]
        with self._open_trajectory(traj_file, recipe["trajectory_format"], recipe["cell_vectors"], fin) as traj:
            traj.forbidden_bonds = {tuple(sorted(pair)) for pair in recipe["forbidden_bonds"]}
            traj.rebuild_topology()
            validate_prepared_setup(traj, prepared_setup)
            self._print_box(traj)
            console.success("Prepared setup matches the current trajectory topology.")
        return traj

    def process_compounds(self, traj):
        input_provider = self.input_provider
        frame_idx = 0

        while True:
            console.info("Running compound recognition...")
            console.plain("")
            traj.rebuild_topology()
            console.plain("Detected compound types:")
            compound_types = traj.topology_frame.get_compound_types()
            self._print_compounds(traj, compound_types, show_bonds=True)

            console.plain("")
            should_draw_compounds = input_provider.ask_bool("Draw compounds to PDF?", False)
            if should_draw_compounds:
                for compound_type in compound_types:
                    draw_compound_graph(compound_type, compound_type.type_id + 1)

            is_keep_compounds = input_provider.ask_bool("Accept these molecules (y) or change something (n)", True)
            if is_keep_compounds:
                if frame_idx > 0:
                    traj.rewind_to_first_frame()
                console.success("Accepted compound list.")
                return

            should_break = input_provider.ask_int(
                "Break bonds (1) or repeat molecule recognition at specific frame (2)?",
                1,
            )
            if should_break == 1:
                self.break_bonds(traj)
            else:
                frame_idx = self.skip_to_frame(traj, frame_idx)

            console.plain("")

    def break_bonds(self, traj):
        input_provider = self.input_provider
        while True:
            console.plain("")
            console.plain("Current compounds:")
            compound_types = traj.topology_frame.get_compound_types()
            self._print_compounds(traj, compound_types)

            comp_id = input_provider.ask_int("Which compound to modify?", -1, "[done]") - 1
            if comp_id < 0:
                break

            try:
                compound_type = compound_types[comp_id]
            except IndexError:
                console.warn("Invalid compound number.")
                continue

            break_mode = input_provider.ask_int(
                f"Break specific bonds (1) or all bonds (2) in compound {comp_id + 1} ({compound_type.formula})?",
                1,
                minval=1,
                maxval=2,
            )
            if break_mode == 2:
                self._add_forbidden_bonds_for_local_pairs(traj, compound_type, compound_type.local_bonds)
                console.success(f"Added forbidden bonds for all bonds in compound {comp_id + 1} ({compound_type.formula}).")
                continue

            atom1 = input_provider.ask_str("First atom label to break bond (e.g., O1): ").strip()
            atom2 = input_provider.ask_str("Second atom label to break bond (e.g., H2): ").strip()

            if atom1 not in compound_type.label_to_local_index or atom2 not in compound_type.label_to_local_index:
                console.warn("Invalid atom label(s). Try again.")
                continue

            local_idx1 = compound_type.label_to_local_index[atom1]
            local_idx2 = compound_type.label_to_local_index[atom2]
            self._add_forbidden_bonds_for_local_pairs(traj, compound_type, [(local_idx1, local_idx2)])

            console.success(f"Added forbidden bond between {atom1} and {atom2}.")

    def skip_to_frame(self, traj, frame_idx):
        target_frame = self.input_provider.ask_int("Skip to which frame?", 0)

        if target_frame > frame_idx:
            nframes = target_frame - frame_idx
        else:
            traj.rewind_to_first_frame()
            nframes = target_frame
            frame_idx = 0

        for _ in range(nframes):
            frame_idx += 1
            traj.read_frame()

        return frame_idx

    @contextmanager
    def _open_trajectory(self, traj_file, traj_format, cell_vectors, fin=None):
        """Close on setup failure; ownership passes to the caller on success."""
        if fin is None:
            fin = open(traj_file, "r")
        try:
            traj = load_trajectory(fin, traj_format, cell_vectors)
            traj.read_frame()
            yield traj
        except BaseException:
            fin.close()
            raise

    def _print_box(self, traj):
        a, b, c = traj.box_size
        console.key_value("Cell vectors", f"a={a:.4f}  b={b:.4f}  c={c:.4f}")

    def _add_forbidden_bonds_for_local_pairs(self, traj, compound_type, local_pairs):
        molecule_atom_ids = traj.topology_frame.get_molecule_atom_ids(compound_type)
        for atom_ids in molecule_atom_ids:
            for local_idx1, local_idx2 in local_pairs:
                global_idx1 = int(atom_ids[local_idx1])
                global_idx2 = int(atom_ids[local_idx2])
                traj.forbidden_bonds.add((min(global_idx1, global_idx2), max(global_idx1, global_idx2)))

    def _print_compounds(self, traj, compound_types, *, show_bonds=False):
        for i, compound_type in enumerate(compound_types, start=1):
            count = traj.topology_frame.get_molecule_count(compound_type)
            console.key_value(str(i), f"{compound_type.formula} (Number: {count})", indent=2)

        if not show_bonds:
            return
        for i, compound_type in enumerate(compound_types, start=1):
            console.plain("")
            console.plain(f"Compound {i} ({compound_type.formula}) bond length matrix:")
            bond_lengths = traj.topology_frame.get_average_bond_lengths(compound_type, traj.coords, traj.box_size)
            labels = compound_type.canonical_labels
            distances = {}
            for bond, length in bond_lengths.items():
                a, b = bond.split()
                distances[a, b] = distances[b, a] = f"{length:.4f}"
            console.plain("     " + " ".join(f"{label:>8}" for label in labels))
            for a in labels:
                row = " ".join(f"{distances.get((a, b), '-  '):>8}" for b in labels)
                console.plain(f"{a:>5} {row}")
