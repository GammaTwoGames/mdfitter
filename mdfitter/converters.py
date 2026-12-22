"""
Utility functions for file format conversion using OpenBabel.
"""

import shutil
import subprocess
from pathlib import Path
from typing import Optional, List, Union

from mdfitter.subprocess_utils import run_command


def mol2_to_xyz(
    mol2_file: Union[str, Path],
    xyz_file: Optional[Union[str, Path]] = None,
    add_hydrogens: bool = True,
    extra_args: Optional[List[str]] = None,
    obabel_exe: Union[str, Path] = "obabel",
    timeout: float = 60.0,
) -> Path:
    """
    Convert a .mol2 file to .xyz format using OpenBabel.

    Args:
        mol2_file: Path to input .mol2 file.
        xyz_file: Path for output .xyz file. If None, replaces .mol2 suffix with .xyz.
        add_hydrogens: If True, add explicit hydrogens (-h flag).
        extra_args: Additional command-line arguments for obabel.
        obabel_exe: Path to OpenBabel executable (default 'obabel').
        timeout: Maximum execution time in seconds.

    Returns:
        Path to the generated .xyz file (absolute).

    Raises:
        FileNotFoundError: If input file does not exist or obabel not found.
        subprocess.TimeoutExpired: If conversion exceeds timeout.
        subprocess.CalledProcessError: If obabel returns non-zero exit code.
    """
    mol2 = Path(mol2_file).resolve()
    if not mol2.is_file():
        raise FileNotFoundError(f"Input mol2 file not found: {mol2}")

    # Check if obabel is available
    if not shutil.which(str(obabel_exe)):
        raise FileNotFoundError(f"OpenBabel executable not found: {obabel_exe}")

    # Determine output path
    if xyz_file is None:
        xyz = mol2.with_suffix(".xyz")
    else:
        xyz = Path(xyz_file).resolve()

    # Build command
    cmd = [str(obabel_exe), str(mol2), "-O", str(xyz)]
    if add_hydrogens:
        cmd.append("-h")
    if extra_args:
        cmd.extend(extra_args)

    # Run conversion
    try:
        run_command(cmd, timeout=timeout, capture_output=True)
    except subprocess.CalledProcessError as e:
        # Re-raise with more context
        raise subprocess.CalledProcessError(
            e.returncode, e.cmd,
            output=e.stdout,
            stderr=f"OpenBabel conversion failed: {e.stderr}"
        ) from e

    return xyz

import subprocess
import os

def prmtop_to_frcmod(prmtop_file, output_frcmod, parmed_script=None):
    """
    Convert Amber prmtop to frcmod using ParmEd scripting interface (no coordinates required).

    Args:
        prmtop_file: Path to Amber prmtop file
        output_frcmod: Path where frcmod will be saved
        parmed_script: Optional path to save the generated ParmEd script
    """
    script_content = f"""parm {prmtop_file}
writeFrcmod {output_frcmod}
quit
"""
    
    script_path = parmed_script or 'temp_parmed.in'
    with open(script_path, 'w') as f:
        f.write(script_content)
    
    subprocess.run(['parmed', '-i', script_path], check=True)
    
    if not parmed_script:
        os.remove(script_path)
    
    print(f"FRCMOD saved to: {output_frcmod}")


import subprocess
import os
from pathlib import Path
from typing import Optional

def pdb_to_mol2(pdb_file: str, output_file: Optional[str] = None, obabel_exe: str = "obabel") -> str:
    """
    Convert a PDB file to MOL2 format using OpenBabel.

    Args:
        pdb_file: Path to input PDB file.
        output_file: Path for output MOL2 file. If None, replaces .pdb suffix with .mol2.
        obabel_exe: OpenBabel executable (default 'obabel').

    Returns:
        Path to the generated MOL2 file.
    """
    pdb = Path(pdb_file).resolve()
    if not pdb.is_file():
        raise FileNotFoundError(f"PDB file not found: {pdb}")

    if output_file is None:
        output_file = pdb.with_suffix('.mol2')
    else:
        output_file = Path(output_file).resolve()

    cmd = [obabel_exe, str(pdb), '-O', str(output_file)]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return str(output_file)