"""Generator of conformers via relaxed scans along internal coordinates."""

import os
from typing import List, Dict, Any, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm


from mdfitter.file_utils import mkdir
from mdfitter.orca_wrapper import optimize_geometry, run_orca


def filter_dihedrals_by_central_bond(scan_configs, xyz_lines):
    """
    Groups dihedral scans by the central bond (atoms j and k) and keeps only one representative per bond,
    the one with the most heavy atoms (non-hydrogen) in the quadruple. Prints information about the grouping.

    Args:
        scan_configs: list of scan configuration dicts, each with keys 'type', 'atoms', 'value' etc.
        xyz_lines: list of strings from an XYZ file, each line containing element symbol and coordinates.

    Returns:
        A new list of scan configurations with redundant dihedrals removed.
    """
    # Identify heavy atoms (non-hydrogen)
    elements = [line.split()[0] for line in xyz_lines]
    heavy_atoms = {i for i, elem in enumerate(elements) if elem != 'H'}

    # Separate dihedrals from other scan types
    dihedrals = [cfg for cfg in scan_configs if cfg['type'] == 'D']
    others = [cfg for cfg in scan_configs if cfg['type'] != 'D']

    # Group dihedrals by central bond (j,k)
    groups = {}
    for dih in dihedrals:
        atoms = dih['atoms']  # list of four indices (0‑based)
        j, k = atoms[1], atoms[2]
        key = (j, k)
        groups.setdefault(key, []).append(dih)

    # Select the best dihedral for each group
    selected_dihedrals = []
    for (j,k), dih_list in groups.items():
        if len(dih_list) == 1:
            selected_dihedrals.extend(dih_list)
            continue

        # Choose the one with most heavy atoms in the quadruple
        best_dih = None
        best_count = -1
        for dih in dih_list:
            atoms = dih['atoms']
            count = sum(1 for a in atoms if a in heavy_atoms)
            if count > best_count:
                best_count = count
                best_dih = dih

        selected_dihedrals.append(best_dih)
        print(f"Central bond ({j},{k}): kept dihedral {best_dih['atoms']} "
              f"with {best_count} heavy atoms. Removed {len(dih_list)-1} other(s).")

    # Combine with non‑dihedral scans
    filtered = others + selected_dihedrals
    return filtered

def generate_default_scan_configs(
    internal_coords: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """
    Create default scan configurations for bonds, angles, and dihedrals.

    - Bonds: 11 points in [eq - 0.1, eq + 0.1]
    - Angles: 11 points in [eq - 5.0, eq + 5.0]
    - Dihedrals: 11 points in [eq - 30.0, eq + 30.0]

    Args:
        internal_coords: List of internal coordinate dicts from
                         parse_zmatrix_from_output (each with keys
                         'type', 'atoms', 'value').

    Returns:
        List of scan config dicts, each with keys:
            type: 'B', 'A', or 'D'
            atoms: list of int atom indices
            eq_value: float equilibrium value
            scan_values: list of float values to scan
    """
    configs = []
    for coord in internal_coords:
        coord_type = coord['type']
        if coord_type not in ('B', 'A', 'D'):
            continue
        eq = coord['value']
        if coord_type == 'B':
            start = eq - 0.075
            stop = eq + 0.075
            num = 6
        elif coord_type == 'A':
            start = eq - 10.0
            stop = eq + 10.0
            num = 6
        else:  # 'D'
            start = eq - 30.0
            stop = eq + 30.0
            num = 6
        scan_values = np.linspace(start, stop, num).tolist()
        configs.append({
            'type': coord_type,
            'atoms': coord['atoms'],
            'eq_value': eq,
            'scan_values': scan_values,
        })
    return configs


def run_all_scans(
    scan_configs: List[Dict[str, Any]],
    xyz_lines: List[str],
    method: str,
    orca_bin: str,
    base_work_dir: str,
    charge: int = 0,
    mult: int = 1,
    nprocs: int = 4,
    maxcore: Optional[int] = None,
    show_progress: bool = True,
) -> List[Dict[str, Any]]:
    """
    Run multiple relaxed scans sequentially.
    Returns list of dicts with keys: type, atoms, scan_values, process, error, work_dir.
    """
    mkdir(base_work_dir)
    results = []

    iterator = enumerate(scan_configs)
    if show_progress:
        iterator = tqdm(iterator, total=len(scan_configs), desc="Running scans")

    for i, config in iterator:
        atom_part = "_".join(str(a) for a in config['atoms'])
        folder_name = f"scan_{config['type']}_{atom_part}"
        work_dir = os.path.join(base_work_dir, folder_name)
        mkdir(work_dir)

        scan_dict = {
            'type': config['type'],
            'atoms': config['atoms'],
            'values': config['scan_values'],
        }

        inp_file = os.path.join(work_dir, "scan.inp")
        optimize_geometry(
            filepath=inp_file,
            method=method,
            coordinates=xyz_lines,
            charge=charge,
            mult=mult,
            nprocs=nprocs,
            maxcore=maxcore,
            scan=scan_dict,
        )

        try:
            process = run_orca(inp_file, orca_bin, work_dir=work_dir)
            error = None
        except Exception as e:
            process = None
            error = str(e)

        results.append({
            'type': config['type'],
            'atoms': config['atoms'],
            'scan_values': config['scan_values'],
            'process': process,
            'error': error,
            'work_dir': work_dir,
        })

    return results


def collect_filtered_conformers(scan_results, eq_energy, dest_dir, max_above_kcal=3.0):
    """
    Copy conformers from relaxed scans to destination folder if their energy is within max_above_kcal above eq_energy.
    
    ORCA output files are expected to be named scan.027.xyz (three‑digit number after dot). 
    The second line of each file must contain the energy value (Hartree) as the last token.
    A comment line with scan type, atoms, and scanned value is appended to the second line in the copied file.
    
    Args:
        scan_results: List of scan result dicts from run_all_scans.
        eq_energy: Equilibrium energy (Hartree).
        dest_dir: Destination folder for selected .xyz files.
        max_above_kcal: Maximum allowed energy above equilibrium (kcal/mol).
    """
    mkdir(dest_dir)
    kcal_to_hartree = 0.0015936
    threshold = eq_energy + max_above_kcal * kcal_to_hartree
    kept = 0

    for res in scan_results:
        if res['error']:
            continue
        work_dir = res['work_dir']
        ctype = res['type']
        atoms = res['atoms']
        values = res['scan_values']

        for i in range(len(values)):
            src = os.path.join(work_dir, f"scan.{i+1:03d}.xyz")
            try:
                with open(src) as f:
                    f.readline()
                    line2 = f.readline()
                    energy = float(line2.split()[-1])
            except Exception:
                continue

            if energy > threshold:
                continue

            with open(src) as f:
                lines = f.readlines()
            comment = f" # {ctype}({','.join(map(str,atoms))})={values[i]:.4f}"
            lines[1] = lines[1].rstrip('\n') + comment + '\n'

            dst = os.path.join(dest_dir, f"{ctype}_{'_'.join(map(str,atoms))}_{i+1:03d}.xyz")
            with open(dst, 'w') as f:
                f.writelines(lines)
            kept += 1

    print(f"Kept {kept} conformers in {dest_dir}")

def extract_energies_from_scan(scan_result):
    """
    Read energies from scan.*.xyz files in the scan folder.

    Args:
        scan_result: dict with keys 'work_dir' and 'scan_values'.
                     Files are expected to be named as 'scan.001.xyz', 'scan.002.xyz', etc.

    Returns:
        list of energies (float) in the same order as scan points.
        If a file is missing or unreadable, the corresponding entry is None.
    """
    work_dir = scan_result['work_dir']
    n_points = len(scan_result['scan_values'])
    energies = []
    for i in range(1, n_points + 1):
        fname = os.path.join(work_dir, f"scan.{i:03d}.xyz")
        try:
            with open(fname) as f:
                f.readline()          # skip atom count
                line2 = f.readline()  # second line contains energy
                energy = float(line2.split()[-1])
                energies.append(energy)
        except (IOError, ValueError, IndexError):
            energies.append(None)
    return energies


def plot_scan_profiles(
    scan_results: List[Dict[str, Any]],
    eq_energy: float,
    threshold_kcal: float = 3.0,
) -> None:
    """
    Plot energy vs. scanned coordinate for each successful scan.

    Args:
        scan_results: output from run_all_scans.
        eq_energy: equilibrium energy in Hartree.
        threshold_kcal: energy cut‑off in kcal/mol (drawn as red dashed line).
    """
    kcal_to_hartree = 0.0015936
    threshold = eq_energy + threshold_kcal * kcal_to_hartree

    for res in scan_results:
        if res['error'] is not None:
            continue

        energies = extract_energies_from_scan(res)
        scan_vals = res['scan_values']
        n_points = len(scan_vals)

        # Filter out None values
        valid = [i for i, e in enumerate(energies) if e is not None]
        if not valid:
            continue

        x = [scan_vals[i] for i in valid]
        y = [energies[i] for i in valid]

        plt.figure(figsize=(8, 5))
        plt.plot(x, y, 'o-', label='Energy')
        plt.axhline(y=threshold, color='r', linestyle='--',
                    label=f'{threshold_kcal} kcal/mol threshold')

        # Axis labels with units
        if res['type'] == 'B':
            xlabel = 'Bond length (Å)'
        elif res['type'] == 'A':
            xlabel = 'Angle (deg)'
        elif res['type'] == 'D':
            xlabel = 'Dihedral (deg)'
        else:
            xlabel = 'Coordinate'

        plt.xlabel(xlabel)
        plt.ylabel('Energy (Hartree)')
        plt.title(f"Scan {res['type']}{tuple(res['atoms'])}")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.show()