"""Утилиты для запуска внешних процессов."""

import subprocess
import shlex
from typing import List, Optional, Union


def run_command(
    cmd: Union[str, List[str]],
    shell: bool = False,
    timeout: Optional[float] = None,
    capture_output: bool = True,
) -> subprocess.CompletedProcess:
    """
    Run shell command with error handling.
    
    Args:
        cmd: Command string or list of arguments
        shell: Run through shell (use for pipes, redirections)
        timeout: Timeout in seconds
        capture_output: Capture stdout/stderr
    
    Returns:
        CompletedProcess instance
    
    Raises:
        subprocess.CalledProcessError: If command returns non-zero exit code
        subprocess.TimeoutExpired: If timeout exceeded
    """
    if isinstance(cmd, str) and not shell:
        cmd = shlex.split(cmd)
    
    try:
        result = subprocess.run(
            cmd,
            shell=shell,
            timeout=timeout,
            capture_output=capture_output,
            text=True,
            encoding='utf-8',  # <-- добавлено для корректного декодирования
            check=True
        )
        return result
    except subprocess.CalledProcessError as e:
        print(f"Command failed with exit code {e.returncode}")
        if e.stdout:
            print(f"stdout: {e.stdout}")
        if e.stderr:
            print(f"stderr: {e.stderr}")
        raise
    except subprocess.TimeoutExpired as e:
        print(f"Command timed out after {timeout} seconds")
        raise