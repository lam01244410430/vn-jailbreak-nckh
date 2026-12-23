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
