import subprocess
import sys
from pathlib import Path


def test_reproducibility_jobs_must_be_positive() -> None:
    script = Path(__file__).parents[1] / "scripts" / "check_reproducibility.py"
    result = subprocess.run(
        [sys.executable, str(script), "--jobs", "0"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert "--jobs must be at least 1" in result.stderr


def test_reproducibility_command_options_have_values() -> None:
    from scripts.check_reproducibility import _FULL_CHECKS, _QUICK_CHECKS

    boolean_options = {"--drop-noted"}
    for arguments, _filenames in [*_QUICK_CHECKS, *_FULL_CHECKS]:
        for index, argument in enumerate(arguments):
            if not argument.startswith("--") or argument in boolean_options:
                continue
            following = arguments[index + 1] if index + 1 < len(arguments) else ""
            assert following and not following.startswith("--"), (
                f"{arguments[0]} option {argument} lacks a value"
            )
