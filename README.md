# mdfitter

`mdfitter` is a Python library for fitting classical molecular dynamics force fields
against high-level quantum chemistry (QM) data and experimental observables.

It provides tools for multiple stages of the parameterization workflow: building 3D structures, preprocessing
with AmberTools, computing reference charges and QM energies, generating training
sets (relaxed scans, conformational sampling, MD trajectories), and optimizing force
field parameters with a configurable loss function.

`mdfitter` was also used in the work on the CARS force field for carotenoids:
[Nikolaev et al., *CARS: A General Force Field for Carotenoids*, bioRxiv 2026](https://doi.org/10.64898/2026.07.31.742033).

## Features

- Conformer generation via relaxed scans along internal coordinates (`conf_generator`)
- QM reference calculations: geometry optimization and single-point energies via ORCA (`orca_wrapper`)
- AmberTools integration: topology preprocessing, solvation (`amber_wrapper`)
- Partial charges: AM1-BCC via AmberTools or RESP via ORCA + Multiwfn (`charges`)
- Force field parameter extraction and filtering from structures via ParmEd (`parameters`)
- Configurable loss function for parameter fitting (`loss`)
- Energy evaluation in OpenMM (`openmm_wrapper`)
- Visualization with matplotlib and 3Dmol.js (`visualization`)
- File format conversion with OpenBabel (`converters`)

## Requirements

The library is developed and tested on Linux with Python 3.10. The recommended
installation uses Conda for Python packages and external command-line tools.

Some workflows require additional programs installed separately:

- **ORCA 6.1.1** (tested; used in the CARS study): obtain the appropriate binary
  from the [official ORCA forum](https://orcaforum.kofo.mpg.de/) in accordance
  with its license and installation instructions. Make the executable available
  to `mdfitter` using the relevant wrapper configuration in the example notebooks.
  Parallel ORCA jobs require the full executable path and a compatible MPI
  installation; see the [ORCA documentation](https://www.faccts.de/docs/orca/6.1/).
- **Multiwfn 3.8** (used for RESP charge fitting in `mdfitter.charges`): obtain
  the program from [sobereva.com/multiwfn](http://sobereva.com/multiwfn/) and make
  `Multiwfn` available on `PATH`, or specify its path with `multiwfn_exe`.

AmberTools, OpenBabel and the Python dependencies are included in the Conda
specifications. ORCA and Multiwfn are not bundled with this distribution.

### Recorded working environment

The authors' working environment used Python 3.10.19, AmberTools 24.8,
OpenBabel 3.1.1, NumPy 2.2.6, SciPy 1.15.2, OpenMM 8.2.0, ParmEd 4.3.1,
RDKit 2024.09.2, MDTraj 1.10.3, matplotlib 3.10.8, ORCA 6.1.1 and Multiwfn 3.8.

[`environment-tested.yml`](environment-tested.yml) contains the recorded versions
of direct dependencies, notebook tools and selected packaging tools. It is not
a complete lockfile: transitive dependencies, package builds, CUDA and drivers
are not fixed. GPU simulations require a compatible OpenMM platform, GPU and driver.

## Installation

From the root directory of the extracted mdfitter source archive, create the
recommended Conda environment and install the library from the local source:

```bash
conda env create -f environment.yml
conda activate md_fitter_env
python -m pip install --no-deps .
python -m pip check
python -c "import mdfitter; print('mdfitter import successful')"
```

The `--no-deps` option avoids replacing dependencies already installed by Conda.
For development, use `python -m pip install --no-deps -e .` instead.

Alternatively, to request the direct dependency versions recorded in the
working environment:

```bash
conda env create -f environment-tested.yml
conda activate md_fitter_env_tested
python -m pip install --no-deps .
python -m pip check
python -c "import mdfitter; print('mdfitter import successful')"
```

The version-pinned specification follows the recorded environment's channel
order. If the solver cannot reproduce it on your platform, use the more flexible
`environment.yml`. Neither recipe installs ORCA or Multiwfn automatically.

Both Conda recipes include JupyterLab and notebook dependencies. Start the
example notebooks with:

```bash
jupyter lab
```

If installing the library into a separately prepared Python environment, the
notebook extra can also be requested with `python -m pip install ".[notebooks]"`.
The required external programs must still be configured separately.

## Notebooks

The `notebooks/` directory contains a step-by-step walkthrough of the workflow:

| Notebook | Contents | Status |
|---|---|---|
| `0_loading_molecules.ipynb` | Generate 3D structures from SMILES (OpenBabel) | stable |
| `1_preprocessing.ipynb` | AmberTools preprocessing: topologies, solvation, `parmchk2` | stable |
| `2_charges.ipynb` | Refining partial charges | stable |
| `3_geometry.ipynb` | Training data: QM equilibrium geometries (ORCA) | stable |
| `3_relaxed_surface_scans.ipynb` | Training data: relaxed surface scans along internal coordinates | stable |
| `3_goat.ipynb` | Training data: conformational sampling with GOAT | stable |
| `3_md.ipynb` | Training data: conformations from a short MD trajectory | stable |
| `4_optimization.ipynb` | Configuring the loss and optimizing parameters | **WIP** |

## Project layout

```
mdfitter/                 # the library (import mdfitter)
notebooks/                # walkthrough notebooks (0_loading -> 4_optimization)
pyproject.toml            # packaging metadata and dependencies
environment.yml           # recommended installation environment
environment-tested.yml    # recorded versions of direct dependencies
CITATION.cff              # software and manuscript citation metadata
LICENSE                   # MIT license
```

## Citation

If you use `mdfitter` in your research, please cite the software release and the
associated manuscript. Software citation metadata are available in
[`CITATION.cff`](CITATION.cff). The manuscript is:

> A. Nikolaev, Y. Orlov, V. Khanina, I. Gushchin,
> *CARS: A General Force Field for Carotenoids*, bioRxiv, 2026.
> [https://doi.org/10.64898/2026.07.31.742033](https://doi.org/10.64898/2026.07.31.742033)

## License

[MIT](LICENSE)
