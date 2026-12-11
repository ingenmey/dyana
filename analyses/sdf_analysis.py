from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from analyses.common.base_analysis import BaseAnalysis
from core.atomic_properties import elem_color, elem_number, elem_vdW
from core.geometry import minimum_image
from io_support.console import console
from io_support.output_writer import atom_token, compound_tokens, resolve_output_path, write_table


_ANGSTROM_PER_BOHR = 0.529177210903
_CORNERS = np.array([(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=bool)


@dataclass(frozen=True)
class SDFConfig:
    """Two-atom axial or three-atom Cartesian SDF selection and grid."""

    ref_compound_index: int
    reference_atoms: tuple[str, ...]
    observed_sites: dict[int, list[str]]
    half_width: float = 5.0
    resolution: int = 100
    self_mode: bool = False
    relative_density: bool = False
    cut_plane: bool = False

    def __post_init__(self):
        if self.ref_compound_index < 0:
            raise ValueError("ref_compound_index must be nonnegative.")
        if len(self.reference_atoms) not in (2, 3) or any(not label for label in self.reference_atoms):
            raise ValueError("reference_atoms must contain two or three nonempty selections.")
        if not self.observed_sites or any(index < 0 or not labels for index, labels in self.observed_sites.items()):
            raise ValueError("observed_sites requires nonnegative compound indices and nonempty labels.")
        if not np.isfinite(self.half_width) or self.half_width <= 0:
            raise ValueError("half_width must be finite and positive.")
        if self.resolution < 2:
            raise ValueError("resolution must be at least 2.")
        if self.self_mode and (set(self.observed_sites) != {self.ref_compound_index} or self.relative_density):
            raise ValueError("Self observations must use only the reference compound and absolute density.")
        if len(self.reference_atoms) == 2 and self.cut_plane:
            raise ValueError("The XY cut is available only for the three-atom 3D SDF.")


class SDFAnalysis(BaseAnalysis):
    """Observed atom density around a two-atom axis or in a three-atom frame."""

    def prompt_config(self, provider=None):
        provider = self.get_input_provider(provider)
        ref_index, ref_type = self.compound_selection(role="reference", provider=provider)
        if ref_type.n_local_atoms < 2:
            raise ValueError("SDF requires a reference compound with at least two atoms.")
        axial = provider.ask_bool("Use two-atom axial 2D SDF?", ref_type.n_local_atoms == 2)
        if not axial and ref_type.n_local_atoms < 3:
            raise ValueError("Three-atom 3D SDF requires at least three reference atoms.")
        meanings = ((1, "origin"), (2, "axis")) if axial else (
            (1, "origin"), (2, "X axis"), (3, "XY plane")
        )
        console.plain(f"Available labels: {', '.join(ref_type.canonical_labels)}")
        reference_atoms = tuple(
            provider.ask_str(f"Reference atom {number} ({meaning}) in {ref_type.formula}:")
            for number, meaning in meanings
        )
        self_mode = provider.ask_bool("Observe atoms in the reference molecule itself?", False)
        if self_mode:
            observed_sites = {
                ref_index: self.atom_selection(role="observed", compound=ref_type, provider=provider)
            }
        else:
            observed_sites = {
                index: self.atom_selection(role="observed", compound=compound, provider=provider)
                for index, compound in self.compound_selection(role="observed", multi=True, provider=provider)
            }
        box = np.asarray(self.traj.box_size, dtype=float)
        default_width = min(10.0, float(np.min(box)) / (2 * np.sqrt(2 if axial else 3)))
        half_width = provider.ask_float("SDF extent R (Angstrom):", default_width, minval=1e-12)
        resolution = provider.ask_int("Grid cells per axis:", 100, minval=2)
        relative_density = False
        if not self_mode:
            relative_density = provider.ask_bool("Normalize by eligible observed-atom bulk density?", False)
        cut_plane = provider.ask_bool("Write the XY cut at z = 0?", False) if not axial else False
        return SDFConfig(
            ref_index, reference_atoms, observed_sites, half_width,
            resolution, self_mode, relative_density, cut_plane,
        )

    def configure(self, config: SDFConfig):
        self.bind_config(config)
        topology = self.traj.topology_frame
        (ref_type, self.ref_key), = self.resolve_compound_types([self.ref_compound_index])
        tokens = compound_tokens(self.get_compound_types())
        self.ref_token = tokens[self.ref_key]
        self.ref_elements = ref_type.local_elements
        reference_locals = [topology.resolve_selection(ref_type, [label]).local_indices for label in self.reference_atoms]
        if any(len(indices) != 1 for indices in reference_locals):
            raise ValueError("Each reference atom selection must match exactly one atom in the reference compound.")
        self.reference_locals = tuple(indices[0] for indices in reference_locals)
        if len(set(self.reference_locals)) != len(self.reference_locals):
            raise ValueError("Reference atoms must be distinct.")
        self.axial = len(self.reference_locals) == 2

        self.groups = []
        for index, labels in self.observed_sites.items():
            (compound, key), = self.resolve_compound_types([index])
            selection = topology.resolve_selection(compound, labels)
            if not selection.local_indices:
                raise ValueError(f"No observed atoms matched {labels} in {compound.formula}.")
            elements = {compound.local_elements[local] for local in selection.local_indices}
            if self.axial and len(elements) > 1:
                console.warn(f"Mixed elements in {compound.formula}: plot color uses the first selected atom.")
            self.groups.append({
                "key": key, "formula": compound.formula, "token": tokens[key],
                "labels": labels, "locals": selection.local_indices,
                "element": compound.local_elements[selection.local_indices[0]],
                "counts": np.zeros((self.resolution,) * (2 if self.axial else 3), dtype=np.float64),
                "exposure": 0.0,
            })

        if self.axial:
            self.bond_length_sum = 0.0
        if not self.axial:
            self.reference_sum = np.zeros((len(self.ref_elements), 3), dtype=np.float64)
        self.valid_contexts = 0
        self.skipped_contexts = 0
        self.warned_extent = False
        width = 2 * self.half_width / self.resolution
        console.key_value("SDF axial bin width (Angstrom)" if self.axial else "SDF voxel width (Angstrom)",
                          f"{width:.6g}")
        if self.axial:
            console.key_value("SDF radial bin width (Angstrom)", f"{width / 2:.6g}")
        console.key_value("SDF grid memory (MiB)",
                          f"{len(self.groups) * self.resolution**(2 if self.axial else 3) * 8 / 2**20:.1f}")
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
            raise ValueError("SDF requires positive finite orthorhombic box lengths.")
        if not self.warned_extent and np.sqrt(2 if self.axial else 3) * self.half_width > np.min(box) / 2 + 1e-10:
            console.warn("The SDF region may extend beyond minimum-image coverage; outer bins can be undersampled.")
            self.warned_extent = True

        observed = []
        for group in self.groups:
            ids = (
                topology.get_atom_ids_for_local_indices(group["key"], group["locals"])
                if topology.has_compound_type_key(group["key"]) else np.empty(0, dtype=np.int32)
            )
            tree = cKDTree(np.mod(coords[ids], box), boxsize=box) if len(ids) and not self.self_mode else None
            observed.append((group, ids, tree))

        width = 2 * self.half_width / self.resolution
        search_radius = np.sqrt(2 if self.axial else 3) * self.half_width
        box_volume = np.prod(box)
        for row in rows:
            origin, second = coords[row[list(self.reference_locals[:2])]]
            axis = minimum_image(second - origin, box)
            axis_length = np.linalg.norm(axis)
            if axis_length < 1e-10:
                self.skipped_contexts += 1
                continue
            axis /= axis_length
            if self.axial:
                self.bond_length_sum += axis_length
            else:
                third = coords[row[self.reference_locals[2]]]
                b = minimum_image(third - origin, box)
                normal = np.cross(axis, b)
                normal_length = np.linalg.norm(normal)
                if normal_length <= 1e-8 * np.linalg.norm(b):
                    self.skipped_contexts += 1
                    continue
                ez = normal / normal_length
                axes = np.column_stack((axis, np.cross(ez, axis), ez))
                self.reference_sum += minimum_image(coords[row] - origin, box) @ axes
            self.valid_contexts += 1
            wrapped_origin = np.mod(origin, box)

            for group, ids, tree in observed:
                if self.self_mode:
                    selected = row[list(group["locals"])]
                else:
                    eligible = len(ids) - (len(group["locals"]) if group["key"] == self.ref_key else 0)
                    group["exposure"] += eligible / box_volume
                    if tree is None:
                        continue
                    selected = ids[tree.query_ball_point(wrapped_origin, search_radius)]
                    if group["key"] == self.ref_key:
                        selected = selected[~np.isin(selected, row)]
                if len(selected) == 0:
                    continue
                displacement = minimum_image(coords[selected] - origin, box)
                if self.axial:
                    z = displacement @ axis
                    radial = np.linalg.norm(displacement - z[:, None] * axis, axis=1)
                    inside = (np.abs(z) <= self.half_width) & (radial <= self.half_width)
                    z_bins = np.clip(np.floor((z[inside] + self.half_width) / width).astype(np.intp), 0, self.resolution - 1)
                    r_bins = np.clip(np.floor(radial[inside] / (width / 2)).astype(np.intp), 0, self.resolution - 1)
                    np.add.at(group["counts"], (z_bins, r_bins), 1)
                else:
                    local = displacement @ axes
                    local = local[np.all(np.abs(local) <= self.half_width, axis=1)]
                    if len(local) == 0:
                        continue
                    position = (local + self.half_width) / width - 0.5
                    lower = np.floor(position).astype(np.intp)
                    fraction = position - lower
                    upper = np.clip(lower + 1, 0, self.resolution - 1)
                    lower = np.clip(lower, 0, self.resolution - 1)
                    indices = np.where(_CORNERS[None, :, :], upper[:, None, :], lower[:, None, :])
                    weights = np.prod(np.where(_CORNERS[None, :, :], fraction[:, None, :], 1 - fraction[:, None, :]), axis=2)
                    flat = (indices[:, :, 0] * self.resolution + indices[:, :, 1]) * self.resolution + indices[:, :, 2]
                    np.add.at(group["counts"].ravel(), flat.ravel(), weights.ravel())

    def postprocess(self):
        console.key_value("Valid SDF reference contexts", self.valid_contexts)
        console.key_value("Skipped degenerate references", self.skipped_contexts)
        if not self.valid_contexts:
            console.warn("No valid SDF reference contexts were found.")
            return

        width = 2 * self.half_width / self.resolution
        centers = -self.half_width + (np.arange(self.resolution) + 0.5) * width
        if not self.axial:
            reference_mean = self.reference_sum / self.valid_contexts / _ANGSTROM_PER_BOHR
        ref = self.ref_token
        atoms = "_".join(atom_token([label], "r") for label in self.reference_atoms)
        relative = "relative_" if self.relative_density else ""
        plot_groups = []
        for group in self.groups:
            normalization = group["exposure"] if self.relative_density else self.valid_contexts
            if normalization <= 0:
                console.warn(f"No eligible observed atoms for relative SDF of {group['formula']}.")
                continue
            obs = group["token"]
            observed = atom_token(group["labels"], "o")
            selection = f"{relative}{ref}_{obs}_[{atoms}_{observed}]"
            if self.axial:
                radial_edges = np.linspace(0, self.half_width, self.resolution + 1)
                shell_volumes = np.pi * np.diff(radial_edges**2) * width
                field = group["counts"] / (normalization * shell_volumes[None, :])
                radial_centers = (radial_edges[:-1] + radial_edges[1:]) / 2
                filename = write_table(
                    f"sdf_axial_{selection}.csv", headers=["z/Angstrom", "r_perp/Angstrom", "relative_density" if self.relative_density else "density/Angstrom^-3"],
                    data=((z, r, field[i, j]) for j, r in enumerate(radial_centers) for i, z in enumerate(centers)),
                )
                console.success(f"Saved axial SDF to {filename.name}")
                plot_groups.append((filename.name, f"{group['formula']}: {', '.join(group['labels'])}",
                                    elem_color.get(group["element"], "#808080")))
                continue
            field = group["counts"] / (normalization * width**3)
            path = resolve_output_path(
                f"{selection}.cube", prefix="sdf_",
                companions=("sdf_cut_{}.csv",) if self.cut_plane else (),
            )
            with path.open("w", encoding="ascii") as out:
                out.write("Dyana spatial distribution function\n")
                unit = "relative density (dimensionless)" if self.relative_density else "number density (Angstrom^-3)"
                out.write(f"{unit}; grid coordinates in bohr\n")
                start = centers[0] / _ANGSTROM_PER_BOHR
                out.write(f"{len(self.ref_elements):5d} {start:13.6f} {start:13.6f} {start:13.6f}\n")
                for axis in range(3):
                    vector = np.zeros(3)
                    vector[axis] = width / _ANGSTROM_PER_BOHR
                    out.write(f"{self.resolution:5d} {vector[0]:13.6f} {vector[1]:13.6f} {vector[2]:13.6f}\n")
                for element, point in zip(self.ref_elements, reference_mean):
                    out.write(f"{elem_number.get(element, 0):5d} {0.0:13.6f} {point[0]:13.6f} {point[1]:13.6f} {point[2]:13.6f}\n")
                values = field.ravel()
                for start_index in range(0, len(values), 6):
                    out.write(" ".join(f"{value:.8e}" for value in values[start_index:start_index + 6]) + "\n")
            console.success(f"Saved SDF volume to {path}")

            if self.cut_plane:
                middle = self.resolution // 2
                cut = field[:, :, middle] if self.resolution % 2 else (field[:, :, middle - 1] + field[:, :, middle]) / 2
                cut_name = write_table(
                    path.with_name(f"sdf_cut_{path.stem.removeprefix('sdf_')}.csv"), prepared=True,
                    headers=["x/Angstrom", "y/Angstrom", "relative_density" if self.relative_density else "density/Angstrom^-3"],
                    data=((x, y, cut[i, j]) for j, y in enumerate(centers) for i, x in enumerate(centers)),
                )
                console.success(f"Saved SDF XY cut to {cut_name.name}")

        if plot_groups:
            first, second = (self.ref_elements[local] for local in self.reference_locals)
            atoms = [
                (0.0, elem_color.get(first, "#808080"), elem_vdW.get(first, 1.0)),
                (self.bond_length_sum / self.valid_contexts,
                 elem_color.get(second, "#808080"), elem_vdW.get(second, 1.0)),
            ]
            script_path = resolve_output_path("sdf_axial.py", prefix="plot_", reserved=("{}.png",))
            with script_path.open("w", encoding="utf-8") as script:
                script.write(
                    "from pathlib import Path\n\n"
                    "import matplotlib.pyplot as plt\n"
                    "import numpy as np\n"
                    "from matplotlib.colors import to_rgba\n"
                    "from matplotlib.patches import Circle, Patch\n\n"
                    f"DATA_RADIUS = {self.half_width!r}\n"
                    f"N_BINS = {self.resolution}\n"
                    f"X_RANGE = {(-self.half_width, self.half_width)!r}  # mirrored r_perp\n"
                    f"Z_RANGE = {(-self.half_width, self.half_width)!r}  # bond axis\n"
                    "Y_RANGE = Z_RANGE  # vertical plot axis\n"
                    "FIGURE_SIZE = (7, 7)\n"
                    "DPI = 160\n"
                    "DENSITY_RANGE = (0.90, 1.00)  # fraction of each group's maximum\n"
                    "OVERLAY_ALPHA = 0.65\n"
                    "SHOW_REFERENCE_ATOMS = True\n"
                    "SHOW_BOND = True\n"
                    f"OUTPUT_FILE = {script_path.stem.removeprefix('plot_') + '.png'!r}\n"
                    f"REFERENCE_ATOMS = {atoms!r}  # (z, color, van der Waals radius in Angstrom)\n"
                    f"GROUPS = {plot_groups!r}  # (data file, label, canonical atom color)\n"
                    f"SHOW_GROUPS = {dict.fromkeys((name for name, _, _ in plot_groups), True)!r}\n\n"
                    "active = [group for group in GROUPS if SHOW_GROUPS.get(group[0], False)]\n"
                    "if not active:\n"
                    "    raise SystemExit('Enable at least one group in SHOW_GROUPS.')\n"
                    "if not 0 <= DENSITY_RANGE[0] <= DENSITY_RANGE[1] <= 1:\n"
                    "    raise ValueError('DENSITY_RANGE must lie between 0 and 1.')\n"
                    "fig, ax = plt.subplots(figsize=FIGURE_SIZE, constrained_layout=True)\n"
                    "for filename, label, color in active:\n"
                    "    values = np.loadtxt(Path(__file__).resolve().parent / filename, delimiter=';', ndmin=2)[:, 2]\n"
                    "    field = values.reshape(N_BINS, N_BINS).T  # z rows, radial columns\n"
                    "    mirrored = np.concatenate((field[:, ::-1], field), axis=1)\n"
                    "    maximum = np.nanmax(mirrored)\n"
                    "    if not np.isfinite(maximum) or maximum <= 0:\n"
                    "        continue\n"
                    "    low, high = np.asarray(DENSITY_RANGE) * maximum\n"
                    "    mask = (mirrored >= low) & (mirrored <= high) & (mirrored > 0)\n"
                    "    layer = np.zeros((*mirrored.shape, 4))\n"
                    "    layer[mask] = to_rgba(color, OVERLAY_ALPHA)\n"
                    "    ax.imshow(layer, origin='lower', interpolation='nearest',\n"
                    "              extent=(-DATA_RADIUS, DATA_RADIUS, -DATA_RADIUS, DATA_RADIUS),\n"
                    "              aspect='equal')\n"
                    "if SHOW_BOND:\n"
                    "    ax.plot([0, 0], [REFERENCE_ATOMS[0][0], REFERENCE_ATOMS[1][0]],\n"
                    "            color='black', linewidth=1.5, zorder=5)\n"
                    "if SHOW_REFERENCE_ATOMS:\n"
                    "    for z, atom_color, radius in REFERENCE_ATOMS:\n"
                    "        ax.add_patch(Circle((0, z), radius, color=atom_color, ec='black',\n"
                    "                            linewidth=0.7, zorder=6))\n"
                    "ax.legend(handles=[Patch(facecolor=color, alpha=OVERLAY_ALPHA, label=label)\n"
                    "                   for _, label, color in active])\n"
                    "ax.set_xlim(*X_RANGE)\n"
                    "ax.set_ylim(*Y_RANGE)\n"
                    "ax.set_xlabel('Mirrored r_perp (Angstrom)')\n"
                    "ax.set_ylabel('z (Angstrom)')\n"
                    "fig.savefig(Path(__file__).resolve().parent / OUTPUT_FILE, dpi=DPI)\n"
                )
            console.success(f"Saved axial SDF plotting script to {script_path}")
