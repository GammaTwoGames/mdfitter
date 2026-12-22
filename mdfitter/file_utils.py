"""MDFitter module: Utils for working with file system."""

import os
import shutil
from pathlib import Path
from typing import List, Optional


def mkdir(path: str) -> None:
    """
    Create directory.
    
    Args:
        path: Path to directory
    """
    if os.path.exists(path):
        #print(f"Directory {path} already exists")
        return
    os.makedirs(path)


def read_file(filepath: str, encoding: str = 'utf-8') -> List[str]:
    """
    Read text file lines.
    
    Args:
        filepath: Path to file
        encoding: File encoding (default: utf-8)
    
    Returns:
        List of lines without newline characters
    """
    with open(filepath, 'r', encoding=encoding) as f:
        return [line.rstrip('\n') for line in f]


def write_file(filepath: str, lines: List[str], encoding: str = 'utf-8') -> None:
    """
    Write list of strings to file.
    
    Args:
        filepath: Path to file
        lines: List of strings to write
        encoding: File encoding (default: utf-8)
    """
    with open(filepath, 'w', encoding=encoding) as f:
        for line in lines:
            f.write(line + '\n')


def clean_folder(folder: str, keep_ext: Optional[str] = None) -> None:
    """
    Delete all files in folder except those with specified extension.
    
    Args:
        folder: Path to folder
        keep_ext: Extension to keep (e.g. '.jpg'). If None, delete all.
    """
    for item in Path(folder).iterdir():
        if item.is_file():
            if keep_ext is None or item.suffix != keep_ext:
                item.unlink()


def copy_file(src: str, dst: str) -> None:
    """
    Copy file from src to dst.
    
    Args:
        src: Source file path
        dst: Destination file path
    """
    shutil.copy2(src, dst)


def copy_folder(src: str, dst: str) -> None:
    """
    Copy folder recursively.
    
    Args:
        src: Source folder path
        dst: Destination folder path
    """
    shutil.copytree(src, dst, dirs_exist_ok=True)
