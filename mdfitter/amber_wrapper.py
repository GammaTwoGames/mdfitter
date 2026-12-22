import subprocess
from pathlib import Path
from typing import Dict, Optional, List, Tuple, Union
import shutil

import os


from mdfitter.subprocess_utils import run_command
from mdfitter.file_utils import mkdir, read_file, write_file, copy_file


def run_antechamber(
    input_file: str | Path,
    output_file: str | Path,
    charge_method: str = "bcc",           # "bcc", "resp", "gas", "mul", etc.
    net_charge: int = 0,
    multiplicity: int = 1,
    atom_types: str = "gaff2",            # "gaff" or "gaff2"
    input_format: str = "mol2",
    output_format: str = "mol2",
    sqm_verbose: int = 2,
    keep_intermediates: bool = False,
    extra_args: Optional[List[str]] = None,
    antechamber_exe: Optional[str | Path] = None,
    timeout_sec: Optional[float] = 72000.0,
) -> Tuple[bool, str, str]:
    """
    Run antechamber to assign atom types and partial charges for a single molecule.

    Args:
        input_file: Path to input structure file
        output_file: Desired path for output .mol2 file
        charge_method: Charge calculation method ('bcc' for AM1-BCC, 'resp', 'gas', etc.)
        net_charge: Net molecular charge
        multiplicity: Spin multiplicity (usually 1 for closed-shell)
        atom_types: Atom typing scheme ('gaff' or 'gaff2')
        input_format: Input file format ('mol2', 'pdb', 'sdf', etc.)
        output_format: Output file format (usually 'mol2')
        sqm_verbose: Verbosity level for sqm (0-2, 2 is most informative)
        keep_intermediates: If True, keep temporary files (ANTECHAMBER_*, ATOM* etc.)
        extra_args: Additional command-line flags passed directly to antechamber
        antechamber_exe: Path to antechamber executable if not in $PATH
        timeout_sec: Maximum execution time in seconds

    Returns:
        Tuple[bool, str, str]: (success, stdout, stderr)
    """
    input_path = Path(input_file).resolve()
    output_path = Path(output_file).resolve()

    if not input_path.is_file():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    cmd = [
        "antechamber" if antechamber_exe is None else str(Path(antechamber_exe).resolve()),
        "-i", str(input_path),
        "-fi", input_format,
        "-o", str(output_path),
        "-fo", output_format,
        "-c", charge_method,
        "-nc", str(net_charge),
        "-m", str(multiplicity),
        "-at", atom_types,
        "-s", str(sqm_verbose),
    ]

    if not keep_intermediates:
        cmd.extend(["-pf", "y"])  # purge temporary files

    if extra_args:
        cmd.extend(extra_args)

    try:
        result = run_command(
            cmd=cmd,
            shell=False,
            timeout=timeout_sec,
            capture_output=True,
        )
        return True, result.stdout, result.stderr

    except subprocess.CalledProcessError as e:
        return False, e.stdout or "", e.stderr or f"Exit code: {e.returncode}"
    except subprocess.TimeoutExpired:
        return False, "", f"Timeout after {timeout_sec} seconds"



def process_molecules_config(
    molecules_config: Dict[str, Dict[str, any]],
    output_base_dir: str | Path,
    input_base_dir: Optional[str | Path] = None,
    charge_method: str = "bcc",
    atom_types: str = "gaff2",
    input_format: str = "mol2",
    output_format: str = "mol2",
    work_subdir_suffix: str = "_antechamber",
    final_suffix: str = "_charged",
    keep_work_dirs: bool = False,
    timeout_sec: float = 72000.0,
    antechamber_exe: Optional[str | Path] = None,
) -> List[Tuple[str, bool, str, str, Path | None]]:
    """
    Batch process molecules using a configuration dictionary.

    The config should look like:
    molecules_config = {
        'water': {
            'raw_mol2': 'wat.mol2',          # relative or absolute path
            'charge': 0,
            'mult': 1,
            # optional overrides:
            # 'input_format': 'pdb',
            # 'atom_types': 'gaff',
        },
        'benzene': {
            'raw_mol2': 'benzene.mol2',
            'charge': 0,
            'mult': 1,
        },
        ...
    }

    Args:
        molecules_config: Dict with molecule names as keys and their settings
        output_base_dir: Base directory where results will be collected
        input_base_dir: Optional base path to prepend to 'raw_mol2' if relative
        charge_method: Default charge method if not overridden per molecule
        atom_types: Default atom typing if not overridden
        input_format: Default input format
        output_format: Output format (usually mol2)
        work_subdir_suffix: Suffix for temporary working folders
        final_suffix: Suffix for final output filenames
        keep_work_dirs: Keep temporary per-molecule directories
        timeout_sec: Timeout per molecule
        antechamber_exe: Custom path to antechamber executable

    Returns:
        List of tuples: (mol_name, success, stdout, stderr, final_path_or_None)
    """
    output_base = Path(output_base_dir).resolve()
    mkdir(output_base)

    input_base = Path(input_base_dir).resolve() if input_base_dir else None

    results = []

    for mol_name, cfg in molecules_config.items():
        # Get paths and settings with per-molecule overrides
        raw_path_str = cfg.get('raw_mol2')
        if not raw_path_str:
            results.append((mol_name, False, "", "Missing 'raw_mol2' key in config", None))
            continue

        raw_path = Path(raw_path_str)
        if not raw_path.is_absolute() and input_base is not None:
            raw_path = input_base / raw_path

        if not raw_path.is_file():
            results.append((mol_name, False, "", f"Input file not found: {raw_path}", None))
            continue

        net_charge = cfg.get('charge', 0)
        multiplicity = cfg.get('mult', 1)
        this_charge_method = cfg.get('charge_method', charge_method)
        this_atom_types = cfg.get('atom_types', atom_types)
        this_input_fmt = cfg.get('input_format', input_format)

        work_dir = output_base / f"{mol_name}{work_subdir_suffix}"
        mkdir(work_dir)

        local_input = work_dir / raw_path.name
        copy_file(raw_path, local_input)

        out_local = work_dir / f"{mol_name}.mol2"

        success, stdout, stderr = run_antechamber(
            input_file=local_input,
            output_file=out_local,
            charge_method=this_charge_method,
            net_charge=net_charge,
            multiplicity=multiplicity,
            atom_types=this_atom_types,
            input_format=this_input_fmt,
            output_format=output_format,
            timeout_sec=timeout_sec,
            antechamber_exe=antechamber_exe,
        )

        final_path = None
        if success and out_local.is_file():
            final_name = f"{mol_name}{final_suffix}.mol2"
            final_path = output_base / final_name
            copy_file(out_local, final_path)
        else:
            success = False  # ensure consistency

        results.append((mol_name, success, stdout, stderr, final_path))

        if not keep_work_dirs:
            shutil.rmtree(work_dir, ignore_errors=True)

    return results


def update_atom_types_in_mol2(
    mol2_path: str | Path,
    type_updates: Dict[int, str],
    backup: bool = True
) -> Dict[int, str]:
    """
    Update atom types in a mol2 file (sixth column in @<TRIPOS>ATOM section).

    Args:
        mol2_path: Path to the mol2 file to modify (in-place).
        type_updates: Dictionary mapping atom indices (1‑based) to new GAFF types.
        backup: If True, create a backup copy with '.bak' suffix.

    Returns:
        Dictionary mapping modified indices to their old types (for potential revert).

    Example:
        >>> update_atom_types_in_mol2('ethan_charged.mol2', {3: 'hc', 5: 'ha'})
        {3: 'h1', 5: 'h2'}
    """
    path = Path(mol2_path)
    if not path.exists():
        raise FileNotFoundError(f"Mol2 file not found: {path}")

    # Create backup if requested
    if backup:
        backup_path = path.with_suffix(path.suffix + '.bak')
        import shutil
        shutil.copy2(path, backup_path)

    lines = []
    old_types = {}
    in_atoms = False

    with open(path, 'r') as f:
        for line in f:
            if line.startswith("@<TRIPOS>ATOM"):
                in_atoms = True
                lines.append(line)
                continue
            if line.startswith("@<TRIPOS>"):
                in_atoms = False
                lines.append(line)
                continue
            if in_atoms and line.strip():
                parts = line.split()
                if len(parts) >= 6:
                    idx = int(parts[0])
                    if idx in type_updates:
                        old_type = parts[5]
                        old_types[idx] = old_type
                        parts[5] = type_updates[idx]
                        # Rebuild line preserving original spacing? We'll just use spaces.
                        new_line = "    ".join(parts) + "\n"  # crude but works
                        lines.append(new_line)
                        continue
            # If no changes or not in atom section, keep line as is
            lines.append(line)

    # Write back
    with open(path, 'w') as f:
        f.writelines(lines)

    print(f"Updated atom types for indices: {list(type_updates.keys())}")
    return old_types

def update_charges_in_mol2(
    mol2_path: str | Path,
    new_charges: List[float],
    backup: bool = True
) -> Dict[int, float]:
    """
    Update all partial charges in a mol2 file from a list (atom order).

    Args:
        mol2_path: Path to the mol2 file to modify (in-place).
        new_charges: List of charges in the same order as atoms in the mol2.
        backup: If True, create a backup copy with '.bak' suffix.

    Returns:
        Dictionary mapping atom indices to their old charges.
    """
    path = Path(mol2_path)
    if not path.exists():
        raise FileNotFoundError(f"Mol2 file not found: {path}")

    if backup:
        backup_path = path.with_suffix(path.suffix + '.bak')
        import shutil
        shutil.copy2(path, backup_path)

    lines = []
    old_charges = {}
    in_atoms = False
    atom_idx = 0

    with open(path, 'r') as f:
        for line in f:
            if line.startswith("@<TRIPOS>ATOM"):
                in_atoms = True
                lines.append(line)
                continue
            if line.startswith("@<TRIPOS>"):
                in_atoms = False
                lines.append(line)
                continue
            if in_atoms and line.strip():
                parts = line.split()
                if len(parts) >= 9:
                    if atom_idx >= len(new_charges):
                        raise ValueError(f"List length ({len(new_charges)}) less than number of atoms")
                    old_charge = float(parts[8])
                    idx = int(parts[0])
                    old_charges[idx] = old_charge
                    parts[8] = str(new_charges[atom_idx])
                    line = "    ".join(parts) + "\n"
                    atom_idx += 1
            lines.append(line)

    if atom_idx != len(new_charges):
        raise ValueError(f"List length ({len(new_charges)}) does not match number of atoms ({atom_idx})")

    with open(path, 'w') as f:
        f.writelines(lines)

    return old_charges

def run_parmchk2(
    charged_mol2: str,
    output_dir: str,
    forcefield: str = "gaff2",
    full: bool = False,  # новый параметр
) -> str:
    """
    Run parmchk2 to generate parameter file (.frcmod).

    Args:
        charged_mol2: Path to mol2 file with charges (output of antechamber).
        output_dir: Directory for output files (will be created).
        forcefield: Force field name (used only for naming, not for parmchk2).
        full: If True, add flag `-a Y` to output all parameters (including those already in the force field).

    Returns:
        Path to the generated frcmod file.
    """
    mkdir(output_dir)
    base = os.path.splitext(os.path.basename(charged_mol2))[0].replace("_charged", "")
    frcmod_out = os.path.join(output_dir, f"{base}.frcmod")

    cmd = [
        "parmchk2",
        "-i", charged_mol2,
        "-f", "mol2",
        "-o", frcmod_out,
    ]
    if full:
        cmd.extend(["-a", "Y"])   # выгрузить все параметры
    run_command(cmd)
    return frcmod_out

def build_combined_system(molecules, output_dir, forcefield='gaff2', extra_frcmods=None):
    """
    Create a combined Amber prmtop/inpcrd from multiple molecules.

    Args:
        molecules: list of dicts, each with keys:
            'mol2': path to charged mol2 file,
            'frcmod': optional path to frcmod file or list of paths.
        output_dir: directory for output files.
        forcefield: force field name (e.g., 'gaff2').
        extra_frcmods: optional list of frcmod files to load after all molecules.

    Returns:
        dict with 'prmtop' and 'inpcrd' paths.
    """
    from mdfitter.file_utils import mkdir
    from mdfitter.subprocess_utils import run_command
    import os

    mkdir(output_dir)
    leap_script = os.path.join(output_dir, 'leap_combine.in')
    prmtop_out = os.path.join(output_dir, 'combined.prmtop')
    inpcrd_out = os.path.join(output_dir, 'combined.inpcrd')

    lines = [f'source leaprc.{forcefield}']
    unit_names = []
    for i, mol in enumerate(molecules):
        unit = f'mol{i}'
        lines.append(f'{unit} = loadMol2 {mol["mol2"]}')
        frcmod = mol.get('frcmod')
        if frcmod is not None:
            if isinstance(frcmod, (list, tuple)):
                for fmod in frcmod:
                    lines.append(f'loadAmberParams {fmod}')
            else:
                lines.append(f'loadAmberParams {frcmod}')
        unit_names.append(unit)

    # Load extra frcmods (common parameters)
    if extra_frcmods:
        for fmod in extra_frcmods:
            lines.append(f'loadAmberParams {fmod}')

    lines.append(f'system = combine {{ {" ".join(unit_names)} }}')
    lines.append(f'saveAmberParm system {prmtop_out} {inpcrd_out}')
    lines.append('quit')

    with open(leap_script, 'w') as f:
        f.write('\n'.join(lines))

    run_command(['tleap', '-f', leap_script])
    return {'prmtop': prmtop_out, 'inpcrd': inpcrd_out}

def run_tleap_solvate(
    charged_mol2: str,
    output_dir: str,
    water_model: Optional[str] = "tip3p",
    frcmod_file: Optional[Union[str, List[str]]] = None,
    box_distance: float = 10.0,
    forcefield: str = "gaff2",
    mol_name: str = "MOL",
) -> Dict[str, str]:
    """
    Run tleap to solvate a molecule in a water box (or gas phase if water_model=None).

    Args:
        charged_mol2: Path to mol2 file with charges (from antechamber).
        output_dir: Directory where prmtop and inpcrd will be saved.
        water_model: Water model ("tip3p", "opc") or None for gas phase.
        frcmod_file: Optional path to a single frcmod file or a list of frcmod files.
        box_distance: Distance from molecule to box edge (Å). Ignored if water_model=None.
        forcefield: Force field for the molecule (e.g., "gaff2").
        mol_name: Residue name for the molecule in tleap.

    Returns:
        Dictionary with paths:
            'prmtop': prmtop file
            'inpcrd': inpcrd file
            'pdb': pdb file (solvated or gas‑phase)
    """
    from mdfitter.file_utils import mkdir
    from mdfitter.subprocess_utils import run_command
    import os

    mkdir(output_dir)
    base = os.path.splitext(os.path.basename(charged_mol2))[0].replace("_charged", "")

    # Determine water box parameters (if water_model is given)
    if water_model is not None:
        wm = water_model.lower()
        if wm == "tip3p":
            water_box = "TIP3PBOX"
            leaprc_water = "leaprc.water.tip3p"
        elif wm == "opc":
            water_box = "OPCBOX"
            leaprc_water = "leaprc.water.opc"
        else:
            raise ValueError(f"Unknown water model: {water_model}")
    else:
        water_box = None
        leaprc_water = None

    # Prepare tleap script
    leap_script = os.path.join(output_dir, "leap_solvate.in")
    prmtop_out = os.path.join(output_dir, f"{base}_solvated.prmtop")
    inpcrd_out = os.path.join(output_dir, f"{base}_solvated.inpcrd")
    pdb_out = os.path.join(output_dir, f"{base}_solvated.pdb")

    lines = []
    lines.append(f"source leaprc.{forcefield}")
    if leaprc_water is not None:
        lines.append(f"source {leaprc_water}")
    lines.append(f"{mol_name} = loadmol2 {charged_mol2}")

    # Load frcmod files (single or list)
    if frcmod_file is not None:
        if isinstance(frcmod_file, str):
            frcmod_list = [frcmod_file]
        else:
            frcmod_list = frcmod_file
        for fmod in frcmod_list:
            lines.append(f"loadamberparams {fmod}")

    if water_box is not None:
        lines.append(f"solvateBox {mol_name} {water_box} {box_distance} iso")
    lines.append(f"saveamberparm {mol_name} {prmtop_out} {inpcrd_out}")
    lines.append(f"savepdb {mol_name} {pdb_out}")
    lines.append("quit")

    with open(leap_script, 'w') as f:
        f.write("\n".join(lines))

    run_command(["tleap", "-f", leap_script])

    return {
        'prmtop': prmtop_out,
        'inpcrd': inpcrd_out,
        'pdb': pdb_out,
    }