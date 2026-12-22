import tempfile
import os
from typing import Optional

from mdfitter.subprocess_utils import run_command


def smiles_to_mol2(
    smiles: str,
    output_file: Optional[str] = None,
    add_hydrogens: bool = True,
    optimize: bool = True,
    obabel_exe: str = "obabel",
) -> str:
    """
    Convert a SMILES string to a 3D mol2 file using OpenBabel.
    """
    if output_file is None:
        fd, output_file = tempfile.mkstemp(suffix='.mol2', prefix='mol_')
        os.close(fd)

    # Формируем аргументы без двойных кавычек вокруг SMILES – obabel сам разберёт
    cmd = [obabel_exe, f'-:{smiles}', '-O', output_file, '--gen3d']
    if add_hydrogens:
        cmd.append('-h')
    if optimize:
        cmd.append('--minimize')

    try:
        run_command(cmd)
    except Exception as e:
        print(f"OpenBabel failed: {e}")
        # Проверим, создан ли файл и не пустой ли он
        if os.path.exists(output_file) and os.path.getsize(output_file) == 0:
            os.remove(output_file)
        raise

    if not os.path.exists(output_file) or os.path.getsize(output_file) == 0:
        raise RuntimeError(f"Output file {output_file} is empty or not created.")

    return output_file