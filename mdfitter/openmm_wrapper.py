import os
from pathlib import Path
from typing import Optional

from openmm import app, unit, LangevinIntegrator, MonteCarloBarostat, Platform

from tqdm import tqdm


def run_openmm_simulation(
    prmtop_file: str | Path,
    inpcrd_file: str | Path,
    output_dir: str | Path,
    prod_time_ns: float,
    n_frames: int = 100,
    temperature: float = 300.0,
    pressure: float = 1.0,
    dt_ps: float = 0.002,
    friction: float = 1.0,
    cutoff_nm: float = 1.0,
    platform_name: Optional[str] = None,
    device_index: Optional[str] = None,
    minimize: bool = True,
    eq_steps: int = 5000,  # 10 ps at 0.002 ps/step
) -> dict:
    """
    Run an NPT production simulation in OpenMM from Amber files.

    The function performs:
        1. System creation (PME, cutoff, constraints=HBonds).
        2. Optional energy minimization (100 steps).
        3. Short NPT equilibration (eq_steps steps, default 5000 ≈ 10 ps).
        4. NPT production run (prod_time_ns ns) with trajectory saved as DCD.

    Args:
        prmtop_file: Path to Amber prmtop file.
        inpcrd_file: Path to Amber inpcrd file.
        output_dir: Directory where output files (trajectory, log) will be saved.
        prod_time_ns: Production run length in nanoseconds.
        n_frames: Number of frames to save in the trajectory.
        temperature: Temperature in Kelvin.
        pressure: Pressure in atmospheres.
        dt_ps: Integration time step in picoseconds.
        friction: Langevin friction coefficient in ps⁻¹.
        cutoff_nm: Nonbonded cutoff in nanometers.
        platform_name: OpenMM platform (e.g., 'CUDA', 'CPU'). If None, use fastest available.
        device_index: Device index for CUDA/HIP (e.g., '0').
        minimize: If True, perform 100 steps of energy minimization.
        eq_steps: Number of equilibration steps before production.

    Returns:
        Dictionary with keys:
            'trajectory': path to the DCD file.
            'log': path to the production log file.
            'checkpoint': path to the checkpoint file (optional, not yet implemented).
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Load Amber files
    prmtop = app.AmberPrmtopFile(str(prmtop_file))
    inpcrd = app.AmberInpcrdFile(str(inpcrd_file))

    # Create system
    system = prmtop.createSystem(
        nonbondedMethod=app.PME,
        nonbondedCutoff=cutoff_nm * unit.nanometers,
        constraints=app.HBonds,
    )

    # Barostat (NPT)
    barostat = MonteCarloBarostat(pressure * unit.atmosphere, temperature * unit.kelvin)
    system.addForce(barostat)

    # Integrator
    integrator = LangevinIntegrator(
        temperature * unit.kelvin,
        friction / unit.picosecond,
        dt_ps * unit.picoseconds,
    )

    # Platform
    platform = Platform.getPlatformByName(platform_name) if platform_name else None
    if device_index and platform:
        platform.setPropertyDefaultValue('DeviceIndex', device_index)

    #display(platform)

    # Create simulation object
    simulation = app.Simulation(prmtop.topology, system, integrator, platform)
    simulation.context.setPositions(inpcrd.positions)

    # Optional minimization
    if minimize:
        simulation.minimizeEnergy(maxIterations=100)

    # Short equilibration (no trajectory saving)
    if eq_steps > 0:
        simulation.step(eq_steps)

    # Production: calculate number of steps
    total_steps = int(prod_time_ns * 1000 / dt_ps)  # ns → ps → steps
    steps_per_frame = max(1, total_steps // n_frames)

    traj_file = out_path / 'trajectory.dcd'
    log_file = out_path / 'production.log'

    simulation.reporters.append(app.DCDReporter(str(traj_file), steps_per_frame))
    simulation.reporters.append(app.StateDataReporter(
        str(log_file), steps_per_frame, step=True,
        potentialEnergy=True, kineticEnergy=True, totalEnergy=True,
        temperature=True, density=True, volume=True,
        separator=','
    ))

    simulation.step(total_steps)

    return {
        'trajectory': traj_file,
        'log': log_file,
    }


import mdtraj as md
from pathlib import Path
from typing import List, Optional


def extract_residue_frames_to_xyz(
    dcd_file: str | Path,
    prmtop_file: str | Path,
    output_dir: str | Path,
    residue_name: Optional[str] = None,
) -> List[Path]:
    """
    Extract all frames of a specific residue from a DCD trajectory and save as XYZ files.

    Args:
        dcd_file: Path to the DCD trajectory file.
        prmtop_file: Path to the Amber prmtop topology file.
        output_dir: Directory where XYZ files will be saved.
        residue_name: Name of the residue to extract (e.g., 'MOL'). If None, first residue is used.

    Returns:
        List of paths to the generated XYZ files (one per frame).

    Example:
        >>> files = extract_residue_frames_to_xyz('traj.dcd', 'top.prmtop', 'frames/', 'LIG')
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Load trajectory
    traj = md.load_dcd(str(dcd_file), top=str(prmtop_file))

    # Find residue
    if residue_name is None:
        residue = traj.topology.residue(0)
    else:
        residue = None
        for res in traj.topology.residues:
            if res.name == residue_name:
                residue = res
                break
        if residue is None:
            raise ValueError(f"Residue '{residue_name}' not found in topology.")

    atom_indices = [atom.index for atom in residue.atoms]
    residue_traj = traj.atom_slice(atom_indices)

    # Save each frame as XYZ
    xyz_files = []
    for i in range(residue_traj.n_frames):
        frame = residue_traj[i]
        xyz_file = out_path / f"frame_{i:04d}.xyz"
        frame.save_xyz(str(xyz_file))
        xyz_files.append(xyz_file)

    return xyz_files

from openmm import app, unit, Platform, Context, Vec3
from openmm.openmm import LangevinIntegrator
import numpy as np
from typing import Optional, Union


def minimize_energy(
    prmtop_file: str,
    positions_angstrom: Union[np.ndarray, list],
    output_file: Optional[str] = None,
    max_iterations: int = 500,
    tolerance: float = 1.0,
    platform_name: str = 'CPU',
    device_index: Optional[str] = None,
) -> dict:
    """
    Perform energy minimization starting from given coordinates.

    Uses NoCutoff for electrostatics (gas phase) and no constraints,
    allowing full flexibility of the molecule.

    Args:
        prmtop_file: Path to Amber prmtop file.
        positions_angstrom: Atomic coordinates in Angstrom.
            Can be a numpy array of shape (n_atoms, 3) or a list of arrays/lists.
        output_file: Optional path to save the minimized coordinates as a PDB file.
        max_iterations: Maximum number of minimization steps.
        tolerance: Energy convergence tolerance (kJ/mol/nm).
        platform_name: OpenMM platform ('CPU', 'CUDA', 'OpenCL').
        device_index: Device index for GPU platforms (e.g., '0').

    Returns:
        Dictionary with keys:
            'positions': minimized coordinates as a list of Vec3 objects (in nm).
            'energy': potential energy after minimization (in kJ/mol).
            'positions_angstrom': minimized coordinates as numpy array (shape n_atoms, 3) in Angstrom.
    """
    # Load system from prmtop
    prmtop = app.AmberPrmtopFile(prmtop_file)
    system = prmtop.createSystem(
        nonbondedMethod=app.NoCutoff,   # gas phase, no cutoff
        constraints=None,                # no constraints on bonds
    )

    # Convert input positions from Angstrom to nm
    # positions_angstrom can be a numpy array or a list
    positions_nm = [Vec3(x/10.0, y/10.0, z/10.0) for x, y, z in positions_angstrom]

    # Set up integrator (dummy, required for Simulation)
    integrator = LangevinIntegrator(300 * unit.kelvin, 1.0 / unit.picosecond, 0.002 * unit.picoseconds)

    # Platform
    platform = Platform.getPlatformByName(platform_name)
    if device_index:
        platform.setPropertyDefaultValue('DeviceIndex', device_index)

    # Create simulation and set positions
    simulation = app.Simulation(prmtop.topology, system, integrator, platform)
    simulation.context.setPositions(positions_nm)

    # Minimize
    simulation.minimizeEnergy(maxIterations=max_iterations, tolerance=tolerance * unit.kilojoule_per_mole / unit.nanometer)

    # Get final state
    state = simulation.context.getState(getEnergy=True, getPositions=True)
    final_positions_nm = state.getPositions()
    final_energy_kj = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)

    # Convert final positions to Angstrom as numpy array
    final_positions_angstrom = np.array([[pos.x, pos.y, pos.z] for pos in final_positions_nm]) * 10.0

    # Optionally save as PDB
    if output_file:
        with open(output_file, 'w') as f:
            app.PDBFile.writeFile(prmtop.topology, final_positions_nm, f)

    return {
        'positions': final_positions_nm,
        'energy': final_energy_kj,
        'positions_angstrom': final_positions_angstrom,
    }