#!/usr/bin/env python3
"""CLI entry point for Dyana's supported interactive workflow."""

import argparse
import importlib
import subprocess
import sys
from pathlib import Path

from core import constants
from core.app_config import load_app_config
from io_support.console import console
from io_support.input_providers import FileInputProvider, InteractiveInputProvider
from io_support.output_writer import configure_output, protect_inputs, resolve_output_path, restore_output
from io_support.run_header import build_run_header, render_run_header
from workflow.workflow_prompts import WorkflowPrompts

AVAILABLE_ANALYSES = [
    ("s", "Static"),
    ("a", "rdf", "Radial distribution function", "analyses.rdf_analysis", "RDF"),
    ("a", "adf", "Angular distribution function", "analyses.adf_analysis", "ADF"),
    ("a", "cdf", "Combined distribution function", "analyses.cdf_analysis", "CDFAnalysis"),
    ("a", "dens", "Particle density", "analyses.density_analysis", "DensityAnalysis"),
    ("a", "ncount", "Resolved neighbour-count probability", "analyses.neighbor_count_analysis", "NeighborCountAnalysis"),
    ("a", "perc", "Hydrogen-bond percolation pathway analysis", "analyses.percolation_analysis", "PercolationAnalysis"),
    ("a", "cluster", "Cluster composition histogram", "analyses.cluster_analysis", "ClusterAnalysis"),

    ("s", "Dynamic"),
    ("a", "pccf", "Proton coupling / transfer-chain correlation", "analyses.pccf_analysis", "PCCFAnalysis"),
    ("a", "dacf", "Dimer existence autocorrelation function", "analyses.dacf_analysis", "DACFAnalysis"),
    ("a", "idcf", "Identity autocorrelation function", "analyses.idcf_analysis", "IDCFAnalysis"),
    ("a", "cmsd", "Charge mean-square displacement", "analyses.charge_msd_analysis", "ChargeMSDAnalysis"),
    ("a", "hbond", "Reactive hydrogen-bond dynamics", "analyses.hbond_analysis", "HBondAnalysis"),

    ("s", "Local Structure"),
    ("a", "top", "Tetrahedral order parameter", "analyses.top_analysis", "TetrahedralOrderAnalysis"),
    ("a", "lsi", "Local structure index", "analyses.lsi_analysis", "LSIAnalysis"),
    ("a", "q6", "Steinhardt q6/Q6 order parameter", "analyses.q6_analysis", "Q6Analysis"),
]

TRANSFER_ANALYSES = {
    "ptnc": ("Neighbour-count profile around proton-transfer events", "analyses.transfer_neighbor_count_analysis", "TransferNeighborCountAnalysis"),
    "ptxyz": ("XYZ trajectories around proton-transfer events", "analyses.transfer_xyz_analysis", "TransferXYZAnalysis"),
    "ptsdf": ("Transfer-window spatial distribution function", "analyses.transfer_sdf_analysis", "TransferSDFAnalysis"),
    "ptpsdf": ("Transfer-window pseudo spatial distribution function", "analyses.transfer_sdf_analysis", "TransferPSDFAnalysis"),
}

BETA_ANALYSES = {
    "sdf": ("Spatial distribution function", "analyses.sdf_analysis", "SDFAnalysis"),
    "psdf": ("Pseudo spatial distribution function", "analyses.psdf_analysis", "PSDFAnalysis"),
    **TRANSFER_ANALYSES,
}


def determine_traj_format(traj_file):
    """Infer trajectory format from the filename extension."""
    ext = Path(traj_file).suffix.lower()
    if ext in constants.EXT_XYZ:
        return "xyz"
    if ext in constants.EXT_LAMMPS:
        return "lammps"
    raise ValueError(f"Unsupported file extension: {ext}")


def choose_analysis(input_provider, *, beta=False):
    """Prompt for a production analysis or an enabled beta analysis."""
    console.section("Available Analyses")
    analysis_lookup = {}
    for entry in AVAILABLE_ANALYSES:
        if entry[0] == "s":
            console.plain(entry[1], style="cyan")
            continue

        _, key, description, module_name, class_name = entry
        console.key_value(key, description, indent=2)
        analysis_lookup[key] = (module_name, class_name)

    if beta:
        console.plain("Beta", style="cyan")
        for key, (description, module_name, class_name) in BETA_ANALYSES.items():
            console.key_value(key, description, indent=2)
            analysis_lookup[key] = (module_name, class_name)

    while True:
        analysis_choice = input_provider.ask_str("\nChoose an analysis: ").strip()
        if analysis_choice in analysis_lookup:
            if analysis_choice in TRANSFER_ANALYSES:
                console.warn(
                    f"{analysis_choice} is a beta analysis and has not been well tested on systems other than OH- + H2O."
                )
            module_name, class_name = analysis_lookup[analysis_choice]
            module = importlib.import_module(module_name)
            return getattr(module, class_name)
        console.warn("Invalid choice. Please choose an analysis from the above list.")


def main(
    traj_file,
    input_provider=None,
    prepared_setup=None,
    save_prepared_setup_path=None,
    output_dir=".",
    force_overwrite=False,
    console_log_path=None,
    input_log_path=None,
    replay_path=None,
    command_line=None,
    beta=False,
):
    """Run the interactive workflow for one trajectory file."""
    traj_format = determine_traj_format(traj_file)

    workflow_prompts = WorkflowPrompts(input_provider=input_provider)
    input_provider = workflow_prompts.input_provider
    console_log_path = console_log_path or Path(output_dir) / "dyana.log"
    previous_console_state = console.capture_state()
    previous_output_policy = configure_output(output_dir=output_dir, force_overwrite=force_overwrite)
    fin = None
    opened_input_log = False
    try:
        fin = open(traj_file, "r")
        protect_inputs(traj_file, prepared_setup, replay_path)
        console.configure(log_path=None)
        if save_prepared_setup_path is not None:
            save_prepared_setup_path = resolve_output_path(save_prepared_setup_path, explicit=True, rotate=False)
        if input_log_path is None and input_provider.log_file is not None:
            input_log_path = input_provider.log_file.name
        if input_log_path is not None:
            input_log_path = resolve_output_path(input_log_path, explicit=True, rotate=False)
        console_log_path = resolve_output_path(console_log_path, explicit=True)
        if input_log_path is not None and input_provider.log_file is None:
            input_provider.set_log_file(input_log_path)
            opened_input_log = True
        console.configure(log_path=console_log_path)
        header = build_run_header(
            traj_file,
            traj_format=traj_format,
            output_dir=output_dir,
            console_log_path=console_log_path,
            command_line=command_line,
            input_log_path=input_log_path,
            prepared_setup=prepared_setup,
        )
        render_run_header(console, header)

        if prepared_setup is not None:
            traj = workflow_prompts.prepare_trajectory_from_setup(traj_file, prepared_setup, fin=fin)
        else:
            traj = workflow_prompts.prepare_trajectory(
                traj_file,
                traj_format,
                fin=fin,
                save_prepared_setup_path=save_prepared_setup_path,
            )

        analysis_type = choose_analysis(input_provider, beta=beta)
        analysis_type(traj, input_provider=input_provider).run()
    finally:
        if fin is not None:
            fin.close()
        if opened_input_log:
            input_provider.close()
        console.restore_state(previous_console_state)
        restore_output(previous_output_policy)


def cli():
    """Parse CLI arguments and run the supported Dyana entry path."""
    parser = argparse.ArgumentParser(description="Molecular dynamics trajectory analyzer.")
    parser.add_argument("traj_file", help="Path to the XYZ or LAMMPS trajectory")
    parser.add_argument("-i", "--input", type=str, help="Path to the input file")
    parser.add_argument("-o", "--output-dir", type=str, default=".", help="Directory for analysis outputs and default logs")
    parser.add_argument("--beta", action="store_true", help="Enable beta analyses")
    parser.add_argument(
        "--force",
        action="store_true",
        default=bool(load_app_config()["OUTPUT_FORCE_DEFAULT"]),
        help="Overwrite managed output files instead of rotating them",
    )
    parser.add_argument(
        "-l",
        "--log",
        type=str,
        default=None,
        help="Path to the input log file (defaults to <output-dir>/input.log)",
    )
    parser.add_argument("--prepared-setup", type=str, help="Path to a prepared setup JSON file")
    parser.add_argument("--save-prepared-setup", type=str, help="Write the accepted prepared setup to this JSON file")
    args = parser.parse_args()
    log_path = args.log or Path(args.output_dir) / "input.log"

    if args.input is not None:
        input_provider = FileInputProvider(file_path=args.input)
    else:
        input_provider = InteractiveInputProvider()
    command_line = subprocess.list2cmdline(getattr(sys, "orig_argv", sys.argv))

    try:
        main(
            args.traj_file,
            input_provider=input_provider,
            prepared_setup=args.prepared_setup,
            save_prepared_setup_path=args.save_prepared_setup,
            output_dir=args.output_dir,
            input_log_path=log_path,
            replay_path=args.input,
            force_overwrite=args.force,
            command_line=command_line,
            beta=args.beta,
        )
    finally:
        input_provider.close()


if __name__ == "__main__":
    cli()
