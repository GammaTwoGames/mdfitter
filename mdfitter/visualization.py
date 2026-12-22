import py3Dmol
from typing import Optional, List, Any, Union
from pathlib import Path


def show_mol2(
    filepath: Union[str, Path],
    style: str = "stick",
    colorscheme: str = "element",
    width: int = 300,
    height: int = 300,
    highlight_indices: Optional[List[int]] = None,
    show_labels: bool = False,
    label_font_size: int = 12,
    label_color: str = "black",
    **kwargs: Any
) -> py3Dmol.view:
    """
    Display a mol2 file using py3Dmol's built-in parser.

    Args:
        filepath: Path to the mol2 file.
        style: Visualization style ('stick', 'sphere', 'line', 'cross').
        colorscheme: Color scheme for atoms (e.g., 'element', 'Jmol', 'default').
        width: Viewer width in pixels.
        height: Viewer height in pixels.
        highlight_indices: Optional list of atom indices (1‑based) to color black.
        show_labels: If True, display atom numbers as labels.
        label_font_size: Font size for labels (if show_labels=True).
        label_color: Color for labels (if show_labels=True).
        **kwargs: Additional style options passed to setStyle (e.g., radius, scale).

    Returns:
        py3Dmol view object.
    """
    filepath = Path(filepath)
    with open(filepath) as f:
        mol2_data = f.read()

    view = py3Dmol.view(width=width, height=height)
    view.addModel(mol2_data, "mol2")

    # Base style for all atoms
    view.setStyle({style: {"colorscheme": colorscheme, **kwargs}})

    # Highlight specific atoms in black
    if highlight_indices:
        highlight_kwargs = dict(kwargs)
        highlight_kwargs["color"] = "black"
        view.addStyle({'serial': highlight_indices}, {style: highlight_kwargs})

    # Add atom number labels if requested
    if show_labels:
        atoms = _parse_mol2_coordinates(filepath)
        for idx, x, y, z in atoms:  # <-- исправлено: распаковка 4 значений
            view.addLabel(str(idx), {
                "position": {"x": x, "y": y, "z": z},
                "fontSize": label_font_size,
                "fontColor": label_color,
                "showBackground": True,
                "backgroundColor": "white",
                "backgroundOpacity": 0.7,
            })

    view.zoomTo()
    return view


def _parse_mol2_coordinates(mol2_path: Path) -> List[tuple]:
    """
    Parse atom indices and coordinates from a mol2 file (ATOM section).
    Returns list of (index, x, y, z) tuples.
    """
    atoms = []
    with open(mol2_path) as f:
        lines = f.readlines()

    in_atoms = False
    for line in lines:
        if line.startswith("@<TRIPOS>ATOM"):
            in_atoms = True
            continue
        if line.startswith("@<TRIPOS>"):
            in_atoms = False
        if in_atoms and line.strip():
            parts = line.split()
            if len(parts) >= 5:
                idx = int(parts[0])
                x, y, z = map(float, parts[2:5])
                atoms.append((idx, x, y, z))
    return atoms

import py3Dmol
from typing import Optional, List, Tuple


def show_mol2_with_atom_types(
    raw_mol2: str,
    charged_mol2: str,
    width: int = 300,
    height: int = 300,
    bond_style: str = "stick",
    colorscheme: str = "element",
    label_kwargs: Optional[dict] = None,
    show_indices: bool = True,
    separator: str = ":",
    **bond_style_kwargs
) -> py3Dmol.view:
    """
    Display molecule using raw mol2 (correct element colors) with atom type labels from charged mol2,
    optionally including atom indices.

    Args:
        raw_mol2: Path to original mol2 file (used for structure and coordinates).
        charged_mol2: Path to antechamber output mol2 (contains atom types).
        width, height: Viewer dimensions.
        bond_style: Style for bonds (e.g., "stick", "sphere").
        colorscheme: Color scheme (e.g., "element").
        label_kwargs: Appearance of labels (fontColor, fontSize, etc.).
        show_indices: If True, prepend atom index to the label.
        separator: Character between index and type when show_indices=True.
        **bond_style_kwargs: Additional style options for bonds.

    Returns:
        py3Dmol view object.
    """
    # Read coordinates and indices from raw mol2
    atoms_raw = []  # (idx, x, y, z)
    with open(raw_mol2) as f:
        for line in f:
            if line.startswith("@<TRIPOS>ATOM"):
                break
        for line in f:
            if line.startswith("@<TRIPOS>"):
                break
            parts = line.split()
            if len(parts) >= 5:
                idx = int(parts[0])
                x, y, z = map(float, parts[2:5])
                atoms_raw.append((idx, x, y, z))

    # Read atom types from charged mol2
    types = []
    with open(charged_mol2) as f:
        for line in f:
            if line.startswith("@<TRIPOS>ATOM"):
                break
        for line in f:
            if line.startswith("@<TRIPOS>"):
                break
            parts = line.split()
            if len(parts) >= 6:
                types.append(parts[5])  # GAFF atom type

    # Use raw mol2 for the structure
    with open(raw_mol2) as f:
        raw_data = f.read()

    view = py3Dmol.view(width=width, height=height)
    view.addModel(raw_data, "mol2")
    view.setStyle({bond_style: {"colorscheme": colorscheme, **bond_style_kwargs}})

    # Default label style
    default_label = {
        "fontColor": "black",
        "backgroundColor": "lightyellow",
        "fontSize": 12,
        "showBackground": True,
        "backgroundOpacity": 0.7,
    }
    if label_kwargs:
        default_label.update(label_kwargs)

    # Add labels
    for (idx, x, y, z), atype in zip(atoms_raw, types):
        label_text = f"{idx}{separator}{atype}" if show_indices else atype
        view.addLabel(label_text, {"position": {"x": x, "y": y, "z": z}, **default_label})

    view.zoomTo()
    return view

import py3Dmol

def show_pdb(pdb_file: str, width: int = 600, height: int = 400, style: str = 'stick', **kwargs):
    """
    Display a PDB file using py3Dmol.

    Args:
        pdb_file: Path to the PDB file.
        width, height: Viewer dimensions.
        style: 'stick', 'sphere', 'line', or 'cartoon' (for proteins).
        **kwargs: Additional style options (e.g., colorscheme, radius).
    """
    with open(pdb_file) as f:
        pdb_data = f.read()

    view = py3Dmol.view(width=width, height=height)
    view.addModel(pdb_data, 'pdb')
    view.setStyle({style: kwargs})
    view.zoomTo()
    return view  # в Jupyter достаточно вернуть view, чтобы он отобразился


import matplotlib.pyplot as plt
import numpy as np
from typing import List


def plot_charge_distribution(all_charges: List[List[float]]) -> None:
    """
    Create two plots: violin plot of charge distributions and error bar plot (mean ± SEM).

    Args:
        all_charges: List of charge lists, each inner list corresponds to one conformation.
                     Length of inner lists must be equal (number of atoms).
    """
    charges = np.array(all_charges).T  # shape (n_atoms, n_frames)
    n_atoms = charges.shape[0]

    # Calculate statistics
    means = np.mean(charges, axis=1)
    sems = np.std(charges, axis=1, ddof=1) / np.sqrt(charges.shape[1])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Violin plot
    parts = ax1.violinplot(charges.T, positions=range(n_atoms), showmeans=True, showmedians=False)
    ax1.set_xlabel('Atom index')
    ax1.set_ylabel('Charge (e)')
    ax1.set_title('Violin plot of RESP charges per atom')
    ax1.set_xticks(range(n_atoms))
    ax1.set_xticklabels([str(i+1) for i in range(n_atoms)])

    # Error bar plot (mean ± SEM)
    ax2.errorbar(range(n_atoms), means, yerr=sems, fmt='o-', capsize=4)
    ax2.set_xlabel('Atom index')
    ax2.set_ylabel('Charge (e)')
    ax2.set_title('Mean RESP charges with ± SEM')
    ax2.set_xticks(range(n_atoms))
    ax2.set_xticklabels([str(i+1) for i in range(n_atoms)])

    plt.tight_layout()
    plt.show()