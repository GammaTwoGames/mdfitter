"""Utility functions for extracting, filtering and displaying force field parameters from a ParmEd structure."""

import parmed as pmd
from typing import List, Tuple, Any, Optional


def filter_by_atom_types(parameters: List, target_types: List[str], mode: str = 'any') -> List:
    """
    Filter bonds/angles/dihedrals by atom types.

    Args:
        parameters: list of entries, each entry = [atom_types_list, values_list]
        target_types: list of atom type strings (e.g., ['c3', 'oh', 'ho'])
        mode: 'any' – keep if any atom type matches; 'all' – keep only if all atoms match

    Returns:
        filtered list
    """
    target_set = set(target_types)
    filtered = []
    for entry in parameters:
        atom_types = entry[0]  # list of atom types for this interaction
        if mode == 'any':
            if any(t in target_set for t in atom_types):
                filtered.append(entry)
        elif mode == 'all':
            if all(t in target_set for t in atom_types):
                filtered.append(entry)
        else:
            raise ValueError("mode must be 'any' or 'all'")
    return filtered


def extract_parameters(parm: pmd.Structure) -> Tuple[List, List, List]:
    """
    Extract unique bond, angle and dihedral parameters from a ParmEd structure.

    Args:
        parm: A loaded ParmEd structure (e.g., from pmd.load_file()).

    Returns:
        bonds: list of [atom_types, [k, req]]
        angles: list of [atom_types, [k, theteq]]
        dihedrals: list of [atom_types, [phi_k, per, phase]]
    """
    bonds = []
    for d in parm.bonds:
        bond = [[d.atom1.type, d.atom2.type], [d.type.k, d.type.req]]
        if bond not in bonds:
            bonds.append(bond)

    angles = []
    for d in parm.angles:
        angle = [[d.atom1.type, d.atom2.type, d.atom3.type], [d.type.k, d.type.theteq]]
        if angle not in angles:
            angles.append(angle)

    dihedrals = []
    for d in parm.dihedrals:
        dihedral = [[d.atom1.type, d.atom2.type, d.atom3.type, d.atom4.type],
                    [d.type.phi_k, d.type.per, d.type.phase]]
        if dihedral not in dihedrals:
            dihedrals.append(dihedral)

    return bonds, angles, dihedrals


def print_parameters(bonds: List, angles: List, dihedrals: List) -> None:
    """
    Pretty‑print the parameter lists.

    Args:
        bonds, angles, dihedrals: as returned by extract_parameters().
    """
    print("\n" + "="*60)
    print("BOND PARAMETERS")
    print("="*60)
    for i, (atoms, (k, req)) in enumerate(bonds, 1):
        print(f"{i:3}. {atoms[0]}–{atoms[1]} | k = {k:8.2f} kcal/(mol·Å²) | req = {req:6.3f} Å")

    print("\n" + "="*60)
    print("ANGLE PARAMETERS")
    print("="*60)
    for i, (atoms, (k, theteq)) in enumerate(angles, 1):
        print(f"{i:3}. {atoms[0]}–{atoms[1]}–{atoms[2]} | k = {k:8.2f} kcal/(mol·rad²) | θeq = {theteq:6.2f}°")

    print("\n" + "="*60)
    print("DIHEDRAL PARAMETERS")
    print("="*60)
    for i, (atoms, (phi_k, per, phase)) in enumerate(dihedrals, 1):
        print(f"{i:3}. {atoms[0]}–{atoms[1]}–{atoms[2]}–{atoms[3]} | V = {phi_k:8.3f} kcal/mol | per = {per:2d} | phase = {phase:6.2f}°")


def print_parameters_from_prmtop(prmtop_file: str, target_types: Optional[List[str]] = None, mode: str = 'any') -> None:
    """
    Load a prmtop file and print its parameters, optionally filtered by atom types.

    Args:
        prmtop_file: Path to an Amber prmtop file.
        target_types: List of atom type strings (e.g., ['c3', 'hc']). If None, print all.
        mode: 'any' – keep if any atom type matches; 'all' – keep only if all atoms match.
    """
    parm = pmd.load_file(prmtop_file)
    bonds, angles, dihedrals = extract_parameters(parm)

    if target_types is not None:
        bonds = filter_by_atom_types(bonds, target_types, mode)
        angles = filter_by_atom_types(angles, target_types, mode)
        dihedrals = filter_by_atom_types(dihedrals, target_types, mode)

    print_parameters(bonds, angles, dihedrals)