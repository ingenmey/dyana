# ĐYANA

ĐYANA is a molecular dynamics trajectory post-processing tool for interactive
and programmatic analysis of molecular structure, local order, and dynamics
in XYZ and LAMMPS trajectories.

## Production analyses

- radial distribution function (`rdf`)
- angular distribution function (`adf`)
- combined distribution function (`cdf`)
- proton coupling / transfer-chain correlation (`pccf`)
- dimer existence autocorrelation function (`dacf`, distance and/or nearest-neighbour selector)
- identity autocorrelation function (`idcf`)
- charge mean-square displacement (`cmsd`)
- reactive hydrogen-bond dynamics (`hbond`)
- hydrogen-bond percolation pathway analysis (`perc`)
- one-dimensional density profile (`dens`)
- resolved / multi-dimensional neighbour-count analysis (`ncount`)
- cluster composition histogram (`cluster`)
- tetrahedral order parameters (`top`)
- Steinhardt `q6`, Lechner-Dellago `qbar6`, and global `Q6` (`q6`)
- local structure index (`lsi`)

## Install and Run

Requires Python 3.10 or later. From the project directory:

```bash
python -m pip install .
dyana trajectory.xyz -o results
```

LAMMPS dumps with a `.lmp` or `.lammpstrj` extension are also supported.
Use `dyana --help` for options, including `-i` to replay an input log and
`--save-prepared-setup` / `--prepared-setup` to save and reuse topology settings.
The default bond settings are in `core/config.json`.

Analysis tables use semicolon-separated `.csv` with a `#` column header.
Use `-o` to choose an output directory. Existing analysis files and `dyana.log`
are backed up as `#1#...`, `#2#...`, etc., unless `--force` is used. `input.log`
is replaced only after the trajectory path and extension pass the startup
checks. It is not rotated.

Use `dyana trajectory.xyz --beta` to enable `sdf`, `psdf`, and the proton-transfer
event-conditioned analyses (`ptnc`, `ptxyz`, `ptsdf`, `ptpsdf`). The event-conditioned
analyses have not been well tested on systems other than OH- + H2O.
