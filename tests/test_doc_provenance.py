import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
OUTLINE = (ROOT / "docs/paper_outline.md").read_text(encoding="utf-8")


def _latest_commit(path: str) -> str:
    try:
        result = subprocess.run(
            ["git", "log", "-1", "--format=%h", "--", path],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git history is unavailable")
    commit = result.stdout.strip()
    if not commit:
        pytest.skip("shallow checkout lacks file history")
    return commit


def test_paper_outline_names_the_latest_commit_of_calibrated_rates() -> None:
    commit = _latest_commit("metrics/calibrated_rates.csv")
    assert f"| 2 | 4 | `calibrated_rates.csv` | `{commit}` |" in OUTLINE


def test_paper_outline_names_the_latest_commits_of_sensitivity_sources() -> None:
    metrics_commit = _latest_commit("metrics/sensitivity_peter_consulted.csv")
    rows_commit = _latest_commit("data_labels/peter_consulted_rows.csv")
    assert (
        "| 9 | 5 hoặc phụ lục | `sensitivity_peter_consulted.csv`; "
        f"`data_labels/peter_consulted_rows.csv` | `{metrics_commit}`; `{rows_commit}` |"
    ) in OUTLINE
