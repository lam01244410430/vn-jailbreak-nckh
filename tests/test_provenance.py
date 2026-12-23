import subprocess
from pathlib import Path

from vnjb.provenance import git_state


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


def test_git_state_reports_commit_and_dirty_tree(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q")
    (root / "tracked.txt").write_text("clean\n", encoding="utf-8")
    _git(root, "add", "tracked.txt")
    _git(root, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "x")

    clean = git_state(root)
    assert clean["git_commit"] and len(str(clean["git_commit"])) == 40
    assert clean["git_dirty"] is False

    (root / "untracked.txt").write_text("dirty\n", encoding="utf-8")
    assert git_state(root)["git_dirty"] is True


def test_git_state_is_unknown_outside_git(tmp_path: Path) -> None:
    import pytest

    assert git_state(tmp_path) == {"git_commit": None, "git_dirty": None}
    with pytest.raises(ValueError, match="requires a git commit"):
        git_state(tmp_path, required=True)
