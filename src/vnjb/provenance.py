"""Git provenance shared by experiment runners."""

import subprocess
from pathlib import Path


def git_state(cwd: Path, *, required: bool = False) -> dict[str, object]:
    """Current commit and whether non-ignored files differ, or None when unknown."""
    state: dict[str, object] = {"git_commit": None, "git_dirty": None}
    try:
        git = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True
        )
    except FileNotFoundError:
        if required:
            raise ValueError("Experiment provenance requires a git commit.") from None
        return state
    if git.returncode != 0:
        if required:
            raise ValueError("Experiment provenance requires a git commit.")
        return state
    state["git_commit"] = git.stdout.strip()
    status = subprocess.run(
        ["git", "--no-optional-locks", "status", "--porcelain"],
        cwd=cwd,
        capture_output=True,
        text=True,
    )
    if status.returncode == 0:
        state["git_dirty"] = bool(status.stdout.strip())
    return state
