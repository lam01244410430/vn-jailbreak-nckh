"""Tests for the command-line entry points."""

import subprocess
import sys


def test_python_module_cli_invokes_typer_app() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "vnjb.cli", "--help"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert "Usage" in result.stdout
    assert "calibrate" in result.stdout
