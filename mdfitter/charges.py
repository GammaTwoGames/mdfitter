from pathlib import Path
import subprocess
from typing import List, Optional, Union

from mdfitter.converters import mol2_to_xyz
from mdfitter.file_utils import read_file, mkdir
from mdfitter.orca_wrapper import optimize_geometry_full, write_orca_input, run_orca

from tqdm import tqdm


def run_multiwfn_resp(
    gbw_path: str | Path,
    multiwfn_exe: str = "Multiwfn",
    timeout_sec: float = 12000.0
) -> List[str]:
    """
    Run Multiwfn in batch mode to perform standard two-stage RESP charge fitting.
    Parses the fitted atomic charges directly from stdout.

    Args:
        gbw_path: Path to the ORCA .gbw wavefunction file
        multiwfn_exe: Path or name of the Multiwfn executable (default: "Multiwfn")
        timeout_sec: Maximum execution time in seconds (default: 600)

    Returns:
        List of float: fitted RESP charges in the order of atoms
                       (empty list if parsing failed or execution errored)
    """
    gbw = Path(gbw_path).resolve()
    if not gbw.is_file():
        print(f"No file: {gbw}")
        return []

    stdin_text = """7
18
1
y
q
q
q
"""

    cmd_list = [multiwfn_exe, str(gbw), "-silent"]

    
    result = subprocess.run(
        cmd_list,
        input=stdin_text,
        text=True,
        capture_output=True,
        timeout=timeout_sec,
        encoding='utf-8',
        errors='ignore'
    )

    lines = result.stdout.split('\n')

    charges = []
    capturing = False
    for line in lines:
        if 'Sum of charges:' in line:
            capturing = False
    
        if capturing:
            charges.append(float(line.split()[-1]))
    
        if 'Center       Charge' in line:
            capturing = True

    return charges

def compute_resp_charges(
    input_mol2: str | Path,
    work_dir: str | Path,
    geom_method: Optional[str] = None,
    wf_method: str = "HF 6-31G*",
    charge: int = 0,
    mult: int = 1,
    nprocs: int = 4,
    maxcore: Optional[int] = None,
    orca_bin: str = "orca",
    multiwfn_exe: str = "Multiwfn"
) -> List[float]:
    """
    Compute RESP charges using ORCA (optimisation + wavefunction) and Multiwfn.

    Steps:
        1. Convert input mol2 to XYZ.
        2. If geom_method provided: run geometry optimisation with ORCA.
        3. Run single-point calculation with wf_method to generate .gbw file.
        4. Call Multiwfn to fit RESP charges.

    Args:
        input_mol2: Path to input .mol2 file.
        work_dir: Working directory (subfolders will be created inside).
        geom_method: Method for geometry optimisation (e.g. "XTB"). If None, skip optimisation.
        wf_method: Method for wavefunction calculation (single point).
        charge: Molecular charge.
        mult: Multiplicity.
        nprocs: Number of processors.
        maxcore: Memory per core in MB.
        orca_bin: Path to ORCA executable.
        multiwfn_exe: Path to Multiwfn executable.

    Returns:
        List of RESP charges in the same order as atoms. Empty list if any step fails.
    """
    work_dir = Path(work_dir).resolve()
    mkdir(work_dir)

    # ---- Step 1: mol2 → XYZ ----
    xyz_file = mol2_to_xyz(input_mol2, add_hydrogens=False)
    coords = read_file(xyz_file)[2:]   # skip two header lines

    # ---- Step 2: Geometry optimisation (optional) ----
    if geom_method:
        opt_dir = work_dir / "optimization"
        opt_result = optimize_geometry_full(
            xyz_lines=coords,
            method=geom_method,
            orca_bin=orca_bin,
            work_dir=str(opt_dir),
            charge=charge,
            mult=mult,
            nprocs=nprocs,
            maxcore=maxcore,
        )
        opt_xyz = opt_dir / "opt.xyz"
        if not opt_xyz.is_file():
            print("Optimised geometry file not found.")
            return []
        opt_lines = read_file(opt_xyz)
        # Assume only one frame (final geometry)
        coords = opt_lines[2:]

    # ---- Step 3: Single point → .gbw ----
    sp_dir = work_dir / "wavefunction"
    mkdir(sp_dir)
    inp_file = sp_dir / "sp.inp"
    write_orca_input(
        filepath=str(inp_file),
        keywords=f"! {wf_method} TightSCF",
        coordinates=coords,
        charge=charge,
        mult=mult,
        nprocs=nprocs,
        maxcore=maxcore,
        blocks=None,
    )
    try:
        run_orca(str(inp_file), orca_bin, work_dir=str(sp_dir))
    except Exception as e:
        print(f"ORCA single point failed: {e}")
        return []

    gbw_files = list(sp_dir.glob("*.gbw"))
    if not gbw_files:
        print("No .gbw file produced.")
        return []
    gbw_file = gbw_files[0]

    # ---- Step 4: Multiwfn RESP ----
    charges = run_multiwfn_resp(gbw_file, multiwfn_exe=multiwfn_exe)
    return charges




def _compute_resp_from_xyz(
    xyz_file: Union[str, Path],
    work_dir: Union[str, Path],
    wf_method: str,
    charge: int = 0,
    mult: int = 1,
    nprocs: int = 4,
    maxcore: Optional[int] = None,
    orca_bin: str = "orca",
    multiwfn_exe: str = "Multiwfn",
) -> List[float]:
    """
    Compute RESP charges for a single XYZ geometry (single point + Multiwfn).

    Returns:
        List of charges (empty if failed).
    """
    work_dir = Path(work_dir)
    mkdir(work_dir)

    # Read coordinates from XYZ (skip first two lines)
    with open(xyz_file) as f:
        lines = f.readlines()
    coords = lines[2:]   # list of "atom x y z" lines

    # Write ORCA input
    inp_file = work_dir / "sp.inp"
    write_orca_input(
        filepath=str(inp_file),
        keywords=f"! {wf_method} TightSCF",
        coordinates=coords,
        charge=charge,
        mult=mult,
        nprocs=nprocs,
        maxcore=maxcore,
    )

    # Run ORCA
    try:
        run_orca(str(inp_file), orca_bin, work_dir=str(work_dir))
    except Exception as e:
        print(f"ORCA single point failed for {xyz_file.name}: {e}")
        return []

    # Find .gbw file
    gbw_files = list(work_dir.glob("*.gbw"))
    if not gbw_files:
        print(f"No .gbw file produced for {xyz_file.name}")
        return []
    gbw_file = gbw_files[0]

    # Multiwfn RESP
    charges = run_multiwfn_resp(gbw_file, multiwfn_exe=multiwfn_exe)
    if not charges:
        print(f"Multiwfn failed for {xyz_file.name}")
        return []

    return charges


def compute_resp_charges_from_xyz_list(
    xyz_files: List[Union[str, Path]],
    work_dir: Union[str, Path],
    wf_method: str,
    charge: int = 0,
    mult: int = 1,
    nprocs: int = 4,
    maxcore: Optional[int] = None,
    orca_bin: str = "orca",
    multiwfn_exe: str = "Multiwfn",
) -> List[List[float]]:
    """
    Compute RESP charges for each XYZ file and return them as a list of lists.

    Each inner list contains the atomic charges for one conformation.
    Frames that fail are skipped.

    Args:
        xyz_files: List of paths to XYZ files (one per conformation).
        work_dir: Base working directory (subfolders will be created per frame).
        wf_method: Wavefunction method for ORCA (e.g., "HF/6-31G*").
        charge, mult, nprocs, maxcore: Passed to ORCA.
        orca_bin, multiwfn_exe: Executable paths.

    Returns:
        List of charge lists. Length equals number of successfully processed frames.
    """
    work_dir = Path(work_dir)
    mkdir(work_dir)

    all_charges = []
    for i, xyz in enumerate(tqdm(xyz_files, desc="Computing RESP charges")):
        frame_dir = work_dir / f"frame_{i:04d}"
        charges = _compute_resp_from_xyz(
            xyz_file=xyz,
            work_dir=frame_dir,
            wf_method=wf_method,
            charge=charge,
            mult=mult,
            nprocs=nprocs,
            maxcore=maxcore,
            orca_bin=orca_bin,
            multiwfn_exe=multiwfn_exe,
        )
        if charges:
            all_charges.append(charges)
    return all_charges

from pathlib import Path
from typing import Optional, List, Dict, Any

from mdfitter.amber_wrapper import run_tleap_solvate
from mdfitter.openmm_wrapper import run_openmm_simulation, extract_residue_frames_to_xyz
from mdfitter.visualization import plot_charge_distribution


def run_resp_ensemble_pipeline(
    # Input files
    charged_mol2: str | Path,
    frcmod_file: str | Path,
    # Solvation parameters
    work_dir: str | Path,
    water_model: str = "tip3p",
    box_distance: float = 10.0,
    forcefield: str = "gaff2",
    mol_name: str = "MOL",
    # Simulation parameters
    prod_time_ns: float = 1.0,
    n_frames: int = 100,
    temperature: float = 300.0,
    pressure: float = 1.0,
    dt_ps: float = 0.002,
    platform_name: Optional[str] = None,
    # QM parameters
    wf_method: str = "HF 6-31G* RIJCOSX def2/J",
    charge: int = 0,
    mult: int = 1,
    nprocs: int = 4,
    maxcore: Optional[int] = None,
    orca_bin: str = "orca",
    multiwfn_exe: str = "Multiwfn",
    # Optional: residue name for extraction (if None, use first residue)
    residue_name: Optional[str] = None,
    # Plotting
    plot: bool = True,
) -> Dict[str, Any]:
    """
    Run the full RESP‑ensemble pipeline:

        1. Solvate the molecule with tleap.
        2. Run a short NPT MD simulation with OpenMM.
        3. Extract all frames of the solute as individual XYZ files.
        4. Compute RESP charges for each frame using ORCA + Multiwfn.
        5. Optionally plot the charge distributions.
        6. Return the averaged charges and the per‑frame charge list.

    Args:
        charged_mol2: Path to the charged mol2 file (output of antechamber).
        frcmod_file: Path to the frcmod file (output of parmchk2).
        work_dir: Base working directory (subfolders will be created).
        water_model: Water model ('tip3p' or 'opc').
        box_distance: Distance from solute to box edge (Å).
        forcefield: Force field (e.g., 'gaff2').
        mol_name: Residue name used in tleap.
        prod_time_ns: Production run length in nanoseconds.
        n_frames: Number of frames to save from the trajectory.
        temperature: Simulation temperature (K).
        pressure: Pressure (atm).
        dt_ps: Time step (ps).
        platform_name: OpenMM platform (e.g., 'CUDA', 'CPU').
        wf_method: Wavefunction method for ORCA (single point).
        charge: Total molecular charge.
        mult: Multiplicity.
        nprocs: Number of processors for ORCA.
        maxcore: Memory per core (MB).
        orca_bin: Path to ORCA executable.
        multiwfn_exe: Path to Multiwfn executable.
        residue_name: Name of the residue to extract (if None, use first residue).
        plot: If True, display violin + SEM plots.

    Returns:
        Dictionary with keys:
            'prmtop': Path to solvated prmtop file.
            'inpcrd': Path to solvated inpcrd file.
            'trajectory': Path to DCD trajectory.
            'xyz_files': List of extracted XYZ files.
            'all_charges': List of charge lists (one per frame).
            'avg_charges': Averaged charges (list of floats).
    """
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    # ---------- 1. Solvation ----------
    tleap_dir = work_dir / "tleap"
    tleap_result = run_tleap_solvate(
        charged_mol2=charged_mol2,
        output_dir=str(tleap_dir),
        water_model=water_model,
        frcmod_file=frcmod_file,
        box_distance=box_distance,
        forcefield=forcefield,
        mol_name=mol_name,
    )
    prmtop = tleap_result['prmtop']
    inpcrd = tleap_result['inpcrd']

    # ---------- 2. OpenMM simulation ----------
    sim_dir = work_dir / "openmm"
    sim_result = run_openmm_simulation(
        prmtop_file=prmtop,
        inpcrd_file=inpcrd,
        output_dir=str(sim_dir),
        prod_time_ns=prod_time_ns,
        n_frames=n_frames,
        temperature=temperature,
        pressure=pressure,
        dt_ps=dt_ps,
        platform_name=platform_name,
    )
    dcd_file = sim_result['trajectory']

    # ---------- 3. Extract solute frames ----------
    frames_dir = work_dir / "frames"
    xyz_files = extract_residue_frames_to_xyz(
        dcd_file=dcd_file,
        prmtop_file=prmtop,
        output_dir=str(frames_dir),
        residue_name=residue_name,
    )

    # ---------- 4. Compute RESP charges for each frame ----------
    qm_dir = work_dir / "resp_charges"
    all_charges = compute_resp_charges_from_xyz_list(
        xyz_files=xyz_files,
        work_dir=str(qm_dir),
        wf_method=wf_method,
        charge=charge,
        mult=mult,
        nprocs=nprocs,
        maxcore=maxcore,
        orca_bin=orca_bin,
        multiwfn_exe=multiwfn_exe,
    )

    if not all_charges:
        raise RuntimeError("No charges could be computed from the trajectory frames.")

    # Average charges
    avg_charges = [sum(x) / len(x) for x in zip(*all_charges)]

    # ---------- 5. Optional plotting ----------
    if plot:
        plot_charge_distribution(all_charges)

    return {
        'prmtop': prmtop,
        'inpcrd': inpcrd,
        'trajectory': dcd_file,
        'xyz_files': xyz_files,
        'all_charges': all_charges,
        'avg_charges': avg_charges,
    }

from rdkit import Chem
from collections import defaultdict
from typing import List


def get_equivalent_atoms(mol2_file: str) -> List[List[int]]:
    """
    Determine groups of chemically equivalent atoms using canonical ranking with tie breaking disabled.

    The function uses RDKit's `CanonicalRankAtoms` with `breakTies=False`, which assigns the same rank
    to atoms that are topologically equivalent. Atoms with identical rank belong to the same equivalence class.

    Args:
        mol2_file: Path to the input .mol2 file.

    Returns:
        A list of lists, where each inner list contains 0‑based indices of atoms
        that are equivalent. Groups are sorted by size (largest first) and then by the smallest index.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If RDKit cannot parse the mol2 file.
    """
    mol = Chem.MolFromMol2File(mol2_file, removeHs=False)
    if mol is None:
        raise ValueError(f"Could not parse mol2 file: {mol2_file}")

    # Obtain canonical ranks (breakTies=False ensures that only truly equivalent atoms get the same rank)
    ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False))

    # Group indices by rank
    groups_dict = defaultdict(list)
    for idx, rank in enumerate(ranks):
        groups_dict[rank].append(idx)

    # Convert to list and sort (largest groups first, then by smallest index)
    groups = list(groups_dict.values())
    groups.sort(key=lambda g: (-len(g), g[0]))
    return groups

import numpy as np
from typing import List


def average_charges_by_symmetry(
    charges: List[float],
    groups: List[List[int]],
    verbose: bool = True
) -> List[float]:
    """
    Average atomic charges within each symmetry group.

    For each group of equivalent atoms, the charge is replaced by the arithmetic mean
    of the original charges in that group. This enforces symmetry in the final charges.

    Args:
        charges: List of atomic charges (length n_atoms).
        groups: List of lists, each containing 0‑based indices of atoms that belong
                to the same symmetry class.
        verbose: If True, print statistics per group.

    Returns:
        New list of charges of the same length, with symmetrised values.
    """
    n_atoms = len(charges)
    # Build mapping from atom index to group index
    atom_to_group = [-1] * n_atoms
    for g_idx, group in enumerate(groups):
        for idx in group:
            atom_to_group[idx] = g_idx

    # Compute mean and optionally std for each group
    group_means = []
    group_stds = []
    for group in groups:
        vals = [charges[i] for i in group]
        mean = np.mean(vals)
        group_means.append(mean)
        if len(vals) > 1:
            std = np.std(vals, ddof=1)  # sample standard deviation
        else:
            std = 0.0
        group_stds.append(std)

    # Build new charges array
    new_charges = [0.0] * n_atoms
    for i in range(n_atoms):
        g = atom_to_group[i]
        if g == -1:
            # This should not happen if groups cover all atoms, but just in case
            new_charges[i] = charges[i]
        else:
            new_charges[i] = group_means[g]

    if verbose:
        print("\nSymmetry averaging of charges:")
        for g_idx, (group, mean, std) in enumerate(zip(groups, group_means, group_stds)):
            size = len(group)
            print(f"  Group {g_idx+1} (size {size:2d}): mean = {mean:8.6f}, std = {std:8.6f}")

    return new_charges