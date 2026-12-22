"""Wrapper for ORCA calculations."""

import os
import subprocess
from pathlib import Path
from typing import List, Optional, Union
import numpy as np

from mdfitter.subprocess_utils import run_command
from mdfitter.file_utils import mkdir, read_file, write_file

from tqdm import tqdm


def mol2_to_xyz(
    mol2_file: str | Path,
    xyz_file: str | Path = None,
    add_hydrogens: bool = True,
    obabel_exe: str = "obabel",
) -> Path:
    """
    Convert a .mol2 file to .xyz format using OpenBabel.

    Args:
        mol2_file: Path to the input .mol2 file
        xyz_file: Path to the output .xyz file (if None, uses the same stem with .xyz extension)
        add_hydrogens: Whether to add hydrogens using the -h flag
        obabel_exe: Name or full path to the obabel executable

    Returns:
        Path to the generated .xyz file

    Raises:
        subprocess.CalledProcessError or subprocess.TimeoutExpired if conversion fails
    """
    mol2 = Path(mol2_file)
    if xyz_file is None:
        xyz = mol2.with_suffix(".xyz")
    else:
        xyz = Path(xyz_file)

    cmd = [obabel_exe, str(mol2), "-O", str(xyz)]
    if add_hydrogens:
        cmd.append("-h")

    run_command(cmd, shell=False, capture_output=True, timeout=30.0)

    return xyz


def write_orca_input(
    filepath: str,
    keywords: str,
    coordinates: List[str],
    charge: int = 0,
    mult: int = 1,
    nprocs: int = 4,
    maxcore: Optional[int] = None,
    blocks: Optional[dict] = None,
) -> None:
    """
    Write ORCA input file.
    
    Args:
        filepath: Path to output .inp file
        keywords: String with method/basis settings (e.g. "! B3LYP D4 def2-TZVP")
        coordinates: List of coordinate lines as they appear in XYZ (with newlines)
        charge: Molecular charge
        mult: Multiplicity
        nprocs: Number of processors for PAL block
        maxcore: Memory per core in MB (adds %maxcore block)
        blocks: Dict of additional blocks like geom, scf, etc.
    """
    with open(filepath, 'w') as f:
        f.write(keywords + "\n\n")
        
        f.write("%pal\n")
        f.write(f"    nprocs {nprocs}\n")
        f.write("end\n\n")
        
        if maxcore:
            f.write("%maxcore\n")
            f.write(f"    {maxcore}\n")
        
        if blocks:
            for block_name, content in blocks.items():
                f.write(f"%{block_name}\n")
                for line in content:
                    f.write(f"    {line}\n")
                f.write("end\n\n")
        
        f.write(f"*xyz {charge} {mult}\n")
        for line in coordinates:
            f.write(line.rstrip('\n') + '\n')
        f.write("*")


def optimize_geometry(
    filepath: str,
    method: str,
    coordinates: List[str],
    charge: int = 0,
    mult: int = 1,
    nprocs: int = 4,
    maxcore: Optional[int] = None,
    scan: Optional[dict] = None,
) -> None:
    """
    Create ORCA input for geometry optimization with optional relaxed scan.
    
    Args:
        filepath: Path to output .inp file
        method: Method and basis (e.g. "B3LYP D4 def2-TZVP")
        coordinates: List of coordinate lines
        charge: Molecular charge
        mult: Multiplicity
        nprocs: Number of processors
        maxcore: Memory per core in MB
        scan: Scan settings dict with keys:
            - type: "B", "A", or "D"
            - atoms: tuple (idx1, idx2) or (idx1, idx2, idx3, idx4) for dihedral
            - values: numpy array of scan values
    """
    keywords = f"! {method} TightSCF TightOPT"
    
    blocks = {}
    if scan:
        scan_type = scan["type"]
        atoms = scan["atoms"]
        values = scan["values"]
        
        # Format: B 5 6 = 1.0, 2.0, 3.0
        atoms_str = " ".join(str(i) for i in atoms)
        values_str = "[" + " ".join(f"{v:.6f}" for v in values) + "]"
        
        blocks["geom"] = [
            "scan",
            f"    {scan_type} {atoms_str} {values_str}",
            "end"
        ]
    
    write_orca_input(
        filepath=filepath,
        keywords=keywords,
        coordinates=coordinates,
        charge=charge,
        mult=mult,
        nprocs=nprocs,
        maxcore=maxcore,
        blocks=blocks if blocks else None
    )

def run_orca(
    input_file: str,
    orca_bin: str,
    work_dir: Optional[str] = None,
    timeout: Optional[float] = None,
) -> subprocess.CompletedProcess:
    """
    Run ORCA calculation.
    
    Args:
        input_file: Path to .inp file
        orca_bin: Full path to ORCA executable (e.g. '~/orca_5_0_4/orca')
        work_dir: Working directory (creates if needed)
        timeout: Timeout in seconds
    
    Returns:
        CompletedProcess instance
    """
    if work_dir:
        mkdir(work_dir)
        cmd = f"cd {work_dir} && {orca_bin} {Path(input_file).name}"
    else:
        cmd = f"{orca_bin} {input_file}"
    
    return run_command(cmd, shell=True, timeout=timeout)

def optimize_geometry_full(
    xyz_lines: List[str],
    method: str,
    orca_bin: str,
    work_dir: str,
    charge: int = 0,
    mult: int = 1,
    nprocs: int = 4,
    maxcore: Optional[int] = None,
    scan: Optional[dict] = None,
) -> subprocess.CompletedProcess:
    """
    Run full geometry optimization: create folder, input, run ORCA.
    Returns CompletedProcess with stdout/stderr.
    """
    mkdir(work_dir)
    
    inp_file = os.path.join(work_dir, "opt.inp")
    optimize_geometry(
        filepath=inp_file,
        method=method,
        coordinates=xyz_lines,
        charge=charge,
        mult=mult,
        nprocs=nprocs,
        maxcore=maxcore,
        scan=scan,
    )
    
    return run_orca(inp_file, orca_bin, work_dir=work_dir)

from typing import List, Dict, Any

def get_final_energy(output_text: str) -> float:
    """
    Extract final single point energy from ORCA output.
    
    Args:
        output_text: ORCA output as string (result.stdout)
    
    Returns:
        Final energy in Hartree
    
    Raises:
        ValueError: If energy not found
    """
    lines = output_text.split('\n')
    
    for line in reversed(lines):
        if 'FINAL SINGLE POINT ENERGY' in line:
            return float(line.split()[-1])
    
    raise ValueError("FINAL SINGLE POINT ENERGY not found in output")


def parse_zmatrix_from_output(out_text: str) -> List[Dict[str, Any]]:
    """
    Extract Z-matrix with internal coordinates from ORCA output after optimization.
    
    Args:
        out_text: ORCA output as string (result.stdout)
    
    Returns:
        List of dictionaries, each with keys:
            type: 'B', 'A', or 'D'
            atoms: list of int atom indices (1-based as in ORCA output)
            value: float equilibrium value
    
    Raises:
        ValueError: If optimization did not converge or Z-matrix not found
    """
    lines = out_text.split('\n')
    
    # Find convergence line
    conv_idx = None
    for i, line in enumerate(lines):
        if 'THE OPTIMIZATION HAS CONVERGED' in line:
            conv_idx = i
            break
    if conv_idx is None:
        raise ValueError("Optimization did not converge")
    
    # Z-matrix usually starts ~12 lines after convergence
    start = conv_idx + 12
    zmat_lines = []
    for line in lines[start:]:
        if '---' in line:
            break
        if line.strip():
            zmat_lines.append(line)
    
    if not zmat_lines:
        raise ValueError("Z-matrix not found in output")
    
    result = []
    for line in zmat_lines:
        # Example: '     1. B(C   1,C   0)                1.3369 -0.000024  0.0000    1.3369'
        if '(' not in line or ')' not in line:
            continue
        
        # Coordinate type: last character before '('
        before_paren = line.split('(')[0].strip()
        coord_type = before_paren[-1]
        if coord_type not in ('B', 'A', 'D'):
            continue
        
        # Content inside parentheses, e.g. "C   1,C   0"
        inside = line.split('(')[1].split(')')[0]
        
        # Split by comma to get atom descriptions
        atom_parts = inside.split(',')
        atoms = []
        for part in atom_parts:
            # Remove extra spaces and split into [element, number]
            tokens = part.strip().split()
            if len(tokens) == 2 and tokens[1].isdigit():
                atoms.append(int(tokens[1]))
            # If format differs (unlikely), skip this part
        
        if not atoms:
            continue
        
        # Last value in the line is the equilibrium value
        all_tokens = line.split()
        if not all_tokens:
            continue
        try:
            value = float(all_tokens[-1])
        except ValueError:
            continue
        
        result.append({
            'type': coord_type,
            'atoms': atoms,
            'value': value,
        })
    
    return result



import os
import glob
import tempfile
from typing import Optional


def recompute_xyz_energies(
    input_dir: str,
    output_dir: str,
    method: str,
    orca_bin: str,
    charge: int = 0,
    mult: int = 1,
    optimize: bool = False,
    nprocs: int = 4,
    maxcore: Optional[int] = None,
    file_pattern: str = "*.xyz"
) -> None:
    """
    Recompute energies for all XYZ files in input_dir using a higher QM method.

    For each XYZ file:
        - If optimize=False: single point calculation, geometry unchanged.
        - If optimize=True: geometry optimization, final geometry taken from ORCA output.
    New XYZ files are written to output_dir with updated energy in the second line.
    Original comment (after '#') is preserved.

    Args:
        input_dir: Directory containing input XYZ files.
        output_dir: Directory where recomputed XYZ files will be saved.
        method: ORCA method string (e.g. "B3LYP D4 def2-TZVP").
        orca_bin: Path to ORCA executable.
        charge: Molecular charge.
        mult: Multiplicity.
        optimize: If True, perform geometry optimization; else single point.
        nprocs: Number of processors.
        maxcore: Memory per core in MB.
        file_pattern: Glob pattern for XYZ files (default "*.xyz").
    """
    mkdir(output_dir)
    xyz_files = glob.glob(os.path.join(input_dir, file_pattern))

    for xyz_path in tqdm(xyz_files):
        basename = os.path.basename(xyz_path)
        name, _ = os.path.splitext(basename)

        # Read original XYZ
        lines = read_file(xyz_path)
        natoms = int(lines[0])
        second_line = lines[1]
        comment = second_line.split('#', 1)[-1].strip() if '#' in second_line else ''
        coords = lines[2:2+natoms]

        # Temporary directory for ORCA
        with tempfile.TemporaryDirectory(prefix=f"orca_{name}_") as tmpdir:
            inp_file = os.path.join(tmpdir, "calc.inp")
            keywords = f"! {method} TightSCF" + (" TightOPT" if optimize else "")
            write_orca_input(
                filepath=inp_file,
                keywords=keywords,
                coordinates=coords,
                charge=charge,
                mult=mult,
                nprocs=nprocs,
                maxcore=maxcore,
                blocks=None
            )

            try:
                result = run_orca(inp_file, orca_bin, work_dir=tmpdir)
                energy = get_final_energy(result.stdout)
            except Exception as e:
                print(f"Error processing {basename}: {e}")
                continue

            # Get final geometry
            if optimize:
                opt_xyz = os.path.join(tmpdir, "calc.xyz")
                if os.path.exists(opt_xyz):
                    opt_lines = read_file(opt_xyz)
                    final_coords = opt_lines[2:2+natoms]
                else:
                    print(f"Optimized XYZ not found for {basename}, using input geometry.")
                    final_coords = coords
            else:
                final_coords = coords

            # Write output XYZ with updated energy and preserved comment
            out_lines = [lines[0], f"Coordinates from ORCA-job E {energy:.10f} #{comment}"] + final_coords
            out_path = os.path.join(output_dir, basename)
            write_file(out_path, out_lines)

    print(f"Recomputed {len(xyz_files)} files into {output_dir}")

import os
import subprocess
from typing import List, Optional

from mdfitter.file_utils import mkdir

def goat_calculation(
    filepath: str,
    coordinates: List[str],
    charge: int = 0,
    mult: int = 1,
    nprocs: int = 4,
    maxcore: Optional[int] = None,
) -> None:
    """(исходная функция, оставляем без изменений)"""
    write_orca_input(
        filepath=filepath,
        keywords="!XTB GOAT",
        coordinates=coordinates,
        charge=charge,
        mult=mult,
        nprocs=nprocs,
        maxcore=maxcore,
        blocks=None
    )

def run_goat(
    xyz_lines: List[str],
    work_dir: str,
    orca_bin: str,
    charge: int = 0,
    mult: int = 1,
    nprocs: int = 4,
    maxcore: Optional[int] = None,
) -> subprocess.CompletedProcess:
    """
    Run ORCA GOAT calculation to generate conformational ensemble.

    Creates input file in work_dir, runs ORCA, returns CompletedProcess.

    Args:
        xyz_lines: List of coordinate lines (element x y z).
        work_dir: Working directory (will be created).
        orca_bin: Full path to ORCA executable.
        charge, mult, nprocs, maxcore: Standard ORCA parameters.

    Returns:
        subprocess.CompletedProcess from run_orca.
    """
    mkdir(work_dir)
    inp_file = os.path.join(work_dir, "goat.inp")
    goat_calculation(inp_file, xyz_lines, charge, mult, nprocs, maxcore)
    return run_orca(inp_file, orca_bin, work_dir=work_dir)

import os
import numpy as np
from typing import List, Tuple, Optional

import os
import numpy as np
from typing import List, Tuple, Optional

def filter_goat_conformers(
    ensemble_file: str,
    output_dir: Optional[str] = None,
    energy_window_kcal: float = 5.0,
    max_conformers: Optional[int] = None,
) -> List[Tuple[float, List[str]]]:
    """
    Parse a GOAT ensemble file (multi‑XYZ with energy in second line) and filter conformers.

    Args:
        ensemble_file: Path to the GOAT output file (e.g., goat.finalensemble.xyz).
        output_dir: If provided, each selected conformer is saved as a separate .xyz file in this directory.
        energy_window_kcal: Keep only conformers within this window (kcal/mol) above the global minimum.
        max_conformers: Maximum number of conformers to keep (if None, keep all within window).

    Returns:
        List of tuples (energy_kcal, atom_lines) where atom_lines are the original lines from the file.
    """
    with open(ensemble_file) as f:
        lines = f.readlines()

    conformers = []
    i = 0
    while i < len(lines):
        try:
            natoms = int(lines[i].strip())
        except (ValueError, IndexError):
            i += 1
            continue

        energy_line = lines[i+1].strip()
        energy_hartree = float(energy_line.split()[0])
        energy_kcal = energy_hartree * 627.509

        atom_lines = lines[i+2:i+2+natoms]   # keep original lines
        conformers.append((energy_kcal, atom_lines))
        i += natoms + 2

    if not conformers:
        raise ValueError(f"No valid conformers found in {ensemble_file}")

    # Filter and sort
    energies = np.array([c[0] for c in conformers])
    min_energy = np.min(energies)
    threshold = min_energy + energy_window_kcal
    indices = np.where(energies <= threshold)[0]
    sorted_indices = sorted(indices, key=lambda idx: energies[idx])

    if max_conformers is not None:
        sorted_indices = sorted_indices[:max_conformers]

    selected = [conformers[idx] for idx in sorted_indices]

    # Save if requested
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        for i, (energy, atom_lines) in enumerate(selected):
            filename = os.path.join(output_dir, f"conf_{i+1:03d}.xyz")
            with open(filename, 'w') as f:
                f.write(f"{len(atom_lines)}\n")
                f.write(f"Energy = {energy:.6f} kcal/mol\n")
                f.writelines(atom_lines)
        print(f"Saved {len(selected)} conformers to {output_dir}")

    return selected

import os
import glob
import numpy as np
from shutil import copy2


HARTREE_TO_KCAL = 627.509

def filter_xyz_by_energy(
    input_dir: str,
    output_dir: str,
    energy_window_kcal: float = 5.0,
) -> None:
    """
    Copy XYZ files from input_dir to output_dir if their energy (second line, in Hartree)
    is within energy_window_kcal above the global minimum (converted to kcal/mol).
    """
    os.makedirs(output_dir, exist_ok=True)
    xyz_files = sorted(glob.glob(os.path.join(input_dir, "*.xyz")))

    energies_hartree = []
    valid_files = []
    for f in xyz_files:
        with open(f) as fh:
            fh.readline()               # skip atom count
            line2 = fh.readline().strip()
            # Assume the last token is the energy in Hartree
            energy_hartree = float(line2.split('#')[0].split()[-1])
        energies_hartree.append(energy_hartree)
        valid_files.append(f)

    energies_hartree = np.array(energies_hartree)
    energies_kcal = energies_hartree * HARTREE_TO_KCAL

    min_kcal = np.min(energies_kcal)
    threshold_kcal = min_kcal + energy_window_kcal

    for i, e_kcal in enumerate(energies_kcal):
        if e_kcal <= threshold_kcal:
            dst = os.path.join(output_dir, os.path.basename(valid_files[i]))
            copy2(valid_files[i], dst)

    n_kept = np.sum(energies_kcal <= threshold_kcal)
    print(f"Filtered {n_kept} out of {len(energies_kcal)} files.")
    print(f"Energy window: {energy_window_kcal} kcal/mol above global minimum {min_kcal:.3f} kcal/mol.")