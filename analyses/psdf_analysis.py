from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from analyses.common.base_analysis import BaseAnalysis
from core.atomic_properties import elem_color, elem_vdW
from core.geometry import minimum_image
from io_support.console import console
from io_support.output_writer import atom_token, compound_tokens, resolve_output_path, write_table
from io_support.plot_script_writer import write_2d_plot_script


@dataclass(frozen=True)
class PSDFConfig:
    """Axisymmetric, geometrically corrected two-reference-atom distribution."""

    ref_compound_index: int
    reference_atoms: tuple[str, str]
    observed_sites: dict[int, list[str]]
    half_width: float = 5.0
    resolution: int = 101
    self_mode: bool = False
    radial_correction: bool = True
    cone_correction: bool = True
    mirror_mode: str = "none"

    def __post_init__(self):
        if self.ref_compound_index < 0:
            raise ValueError("ref_compound_index must be nonnegative.")
        if len(self.reference_atoms) != 2 or any(not label for label in self.reference_atoms):
            raise ValueError("reference_atoms must contain two nonempty selections.")
        if not self.observed_sites or any(index < 0 or not labels for index, labels in self.observed_sites.items()):
            raise ValueError("observed_sites requires nonnegative compound indices and nonempty labels.")
        if not np.isfinite(self.half_width) or self.half_width <= 0:
            raise ValueError("half_width must be finite and positive.")
        if self.resolution < 2:
            raise ValueError("resolution must be at least 2.")
        if self.self_mode and set(self.observed_sites) != {self.ref_compound_index}:
            raise ValueError("Self observations must use only the reference compound.")
        if self.mirror_mode not in {"none", "origin", "midpoint"}:
            raise ValueError("mirror_mode must be 'none', 'origin', or 'midpoint'.")


class PSDFAnalysis(BaseAnalysis):
    """Pseudo-SDF around an axis defined by two reference atoms."""

    def prompt_config(self, provider=None):
        provider = self.get_input_provider(provider)
        ref_index, ref_type = self.compound_selection(role="reference", provider=provider)
        if ref_type.n_local_atoms < 2:
            raise ValueError("Pseudo-SDF requires a reference compound with at least two atoms.")
        console.plain(f"Available labels: {', '.join(ref_type.canonical_labels)}")
        reference_atoms = (
            provider.ask_str(f"Reference atom(s) 1 (origin) in {ref_type.formula}:"),
            provider.ask_str(f"Reference atom(s) 2 (axis) in {ref_type.formula}:"),
        )
        self_mode = provider.ask_bool("Observe atoms in the reference molecule itself?", False)
        if self_mode:
            observed_sites = {ref_index: self.atom_selection(role="observed", compound=ref_type, provider=provider)}
        else:
            observed_sites = {
                index: self.atom_selection(role="observed", compound=compound, provider=provider)
                for index, compound in self.compound_selection(role="observed", multi=True, provider=provider)
            }
        box = np.asarray(self.traj.box_size, dtype=float)
        default_width = min(10.0, float(np.min(box)) / (2 * np.sqrt(2)))
        half_width = provider.ask_float("Pseudo-SDF extent R (Angstrom):", default_width, minval=1e-12)
        resolution = provider.ask_int("Grid cells per axis:", 101, minval=2)
        radial_correction = provider.ask_bool("Apply radial correction?", True)
        cone_correction = provider.ask_bool("Apply cone correction?", True)
        mirror_mode = "none"
        if provider.ask_bool("Apply additional axial mirror symmetry?", False):
            mirror_mode = provider.ask_choice("Mirror around", ("origin", "midpoint"), "midpoint")
        return PSDFConfig(
            ref_index, reference_atoms, observed_sites, half_width, resolution,
            self_mode, radial_correction, cone_correction, mirror_mode,
        )

    def configure(self, config: PSDFConfig):
        self.bind_config(config)
        topology = self.traj.topology_frame
        (ref_type, self.ref_key), = self.resolve_compound_types([self.ref_compound_index])
        tokens = compound_tokens(self.get_compound_types())
        self.ref_token = tokens[self.ref_key]
        self.ref_elements = ref_type.local_elements
        reference_locals = [topology.resolve_selection(ref_type, [label]).local_indices for label in self.reference_atoms]
        self.reference_pairs = np.asarray([
            (origin, second)
            for origin in reference_locals[0]
            for second in reference_locals[1]
            if origin != second
        ], dtype=np.intp)
        if len(self.reference_pairs) == 0:
            raise ValueError("The reference selections must form at least one pair of distinct atoms.")
        first_pair = self.reference_pairs[0]
        self.reference_pair_elements = (self.ref_elements[first_pair[0]], self.ref_elements[first_pair[1]])

        self.groups = []
        for index, labels in self.observed_sites.items():
            (compound, key), = self.resolve_compound_types([index])
            selection = topology.resolve_selection(compound, labels)
            if not selection.local_indices:
                raise ValueError(f"No observed atoms matched {labels} in {compound.formula}.")
            self.groups.append({
                "key": key, "formula": compound.formula, "token": tokens[key],
                "labels": labels, "locals": selection.local_indices,
                "counts": np.zeros((self.resolution, self.resolution), dtype=np.float64),
            })

        self.valid_contexts = 0
        self.skipped_contexts = 0
        self.bond_length_sum = 0.0
        self.warned_extent = False
        self.width = 2 * self.half_width / self.resolution
        console.key_value("Pseudo-SDF grid width (Angstrom)", f"{self.width:.6g}")
        console.key_value("Pseudo-SDF grid memory (MiB)",
                          f"{len(self.groups) * self.resolution**2 * 8 / 2**20:.1f}")
        self.mark_configured()

    def process_frame(self):
        topology = self.traj.topology_frame
        if not topology.has_compound_type_key(self.ref_key):
            return
        rows = topology.get_molecule_atom_ids(self.ref_key)
        if len(rows) == 0:
            return
        coords = self.traj.coords
        box = np.asarray(self.traj.box_size, dtype=float)
        if np.any(~np.isfinite(box)) or np.any(box <= 0):
            raise ValueError("Pseudo-SDF requires positive finite orthorhombic box lengths.")
        if not self.warned_extent and np.sqrt(2) * self.half_width > np.min(box) / 2 + 1e-10:
            console.warn("The pseudo-SDF region may extend beyond minimum-image coverage; outer bins can be undersampled.")
            self.warned_extent = True

        observed = []
        for group in self.groups:
            ids = (
                topology.get_atom_ids_for_local_indices(group["key"], group["locals"])
                if topology.has_compound_type_key(group["key"]) else np.empty(0, dtype=np.int32)
            )
            tree = cKDTree(np.mod(coords[ids], box), boxsize=box) if len(ids) and not self.self_mode else None
            observed.append((group, ids, tree))

        half_cell = self.width / 2
        for row in rows:
            for origin, second in coords[row[self.reference_pairs]]:
                axis = minimum_image(second - origin, box)
                bond_length = np.linalg.norm(axis)
                if bond_length < 1e-10:
                    self.skipped_contexts += 1
                    continue
                axis /= bond_length
                self.valid_contexts += 1
                self.bond_length_sum += bond_length
                wrapped_origin = np.mod(origin, box)
                search_radius = np.sqrt(self.half_width**2 + (
                    self.half_width + bond_length if self.mirror_mode == "midpoint" else self.half_width
                )**2)

                for group, ids, tree in observed:
                    if self.self_mode:
                        selected = row[list(group["locals"])]
                    else:
                        if tree is None:
                            continue
                        selected = ids[tree.query_ball_point(wrapped_origin, search_radius)]
                        if group["key"] == self.ref_key:
                            selected = selected[~np.isin(selected, row)]
                    if len(selected) == 0:
                        continue

                    displacement = minimum_image(coords[selected] - origin, box)
                    z = displacement @ axis
                    radial = np.linalg.norm(displacement - z[:, None] * axis, axis=1)
                    distance = np.linalg.norm(displacement, axis=1)
                    weight = np.ones(len(selected), dtype=float)
                    effective_distance = np.maximum(distance, half_cell)
                    if self.radial_correction:
                        weight /= effective_distance
                    if self.cone_correction:
                        sine = np.divide(radial, distance, out=np.zeros_like(radial), where=distance > 0)
                        weight /= np.maximum(sine, np.minimum(1.0, half_cell / effective_distance))

                    x = np.concatenate((radial, -radial))
                    y = np.tile(z, 2)
                    weight = np.tile(weight, 2)
                    if self.mirror_mode != "none":
                        reflected = -y if self.mirror_mode == "origin" else bond_length - y
                        x = np.concatenate((x, x))
                        y = np.concatenate((y, reflected))
                        weight = np.tile(weight, 2)

                    inside = (np.abs(x) <= self.half_width) & (np.abs(y) <= self.half_width)
                    x, y, weight = x[inside], y[inside], weight[inside]
                    if len(x) == 0:
                        continue
                    position = np.column_stack((y, x))
                    position = (position + self.half_width) / self.width - 0.5
                    lower = np.floor(position).astype(np.intp)
                    fraction = position - lower
                    upper = np.clip(lower + 1, 0, self.resolution - 1)
                    lower = np.clip(lower, 0, self.resolution - 1)
                    np.add.at(group["counts"], (lower[:, 0], lower[:, 1]), weight * (1 - fraction[:, 0]) * (1 - fraction[:, 1]))
                    np.add.at(group["counts"], (lower[:, 0], upper[:, 1]), weight * (1 - fraction[:, 0]) * fraction[:, 1])
                    np.add.at(group["counts"], (upper[:, 0], lower[:, 1]), weight * fraction[:, 0] * (1 - fraction[:, 1]))
                    np.add.at(group["counts"], (upper[:, 0], upper[:, 1]), weight * fraction[:, 0] * fraction[:, 1])

    def postprocess(self):
        console.key_value("Valid pseudo-SDF reference contexts", self.valid_contexts)
        console.key_value("Skipped degenerate references", self.skipped_contexts)
        if not self.valid_contexts:
            console.warn("No valid pseudo-SDF reference contexts were found.")
            return

        centers = -self.half_width + (np.arange(self.resolution) + 0.5) * self.width
        ref = self.ref_token
        atoms = "_".join(atom_token([label], "r") for label in self.reference_atoms)
        for group in self.groups:
            total = group["counts"].sum()
            if total <= 0:
                console.warn(f"No pseudo-SDF samples were retained for {group['formula']}.")
                continue
            probability = group["counts"] / total
            obs = group["token"]
            observed = atom_token(group["labels"], "o")
            path = resolve_output_path(
                f"psdf_{ref}_{obs}_[{atoms}_{observed}].csv",
                companions=("plot_{}.py",), reserved=("{}.png", "{}_scale.png"),
            )
            write_table(
                path, prepared=True,
                headers=["r_perp/Angstrom", "z/Angstrom", "probability"],
                data=((r, z, probability[i, j])
                      for i, z in enumerate(centers) for j, r in enumerate(centers)),
            )
            console.success(f"Saved pseudo-SDF to {path.name}")
            first, second = self.reference_pair_elements
            stem = path.stem
            script_path = write_2d_plot_script(
                path.with_name(f"plot_{stem}.py"),
                DATA_FILE=path.name,
                OUTPUT_FILE=f"{stem}.png",
                TITLE=f"{group['formula']}: {', '.join(group['labels'])}",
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
                    (0.0, 0.0, elem_color.get(first, "#808080"), elem_vdW.get(first, 1.0)),
                    (0.0, self.bond_length_sum / self.valid_contexts,
                     elem_color.get(second, "#808080"), elem_vdW.get(second, 1.0)),
                ],
                REFERENCE_BONDS=[(0, 1)],
            )
            console.success(f"Saved pseudo-SDF plotting script to {script_path}")
