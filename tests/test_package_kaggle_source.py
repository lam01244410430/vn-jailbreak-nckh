import importlib.util
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "package_kaggle_source", ROOT / "scripts/package_kaggle_source.py"
)
package_kaggle_source = importlib.util.module_from_spec(spec)
spec.loader.exec_module(package_kaggle_source)


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=root, check=True, capture_output=True, text=True
    ).stdout.strip()


def test_package_contains_only_committed_files_and_working_git_metadata(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test User")
    (repo / ".gitignore").write_text("data/raw_outputs/\nresults/\n", encoding="utf-8")
    (repo / "tracked.txt").write_text("tracked\n", encoding="utf-8")
    _git(repo, "add", ".gitignore", "tracked.txt")
    _git(repo, "commit", "-q", "-m", "initial")
    commit = _git(repo, "rev-parse", "HEAD")
    (repo / "data/raw_outputs").mkdir(parents=True)
    (repo / "data/raw_outputs/shard.json").write_text("private", encoding="utf-8")
    (repo / "results").mkdir()
    (repo / "results/labels.csv").write_text("private", encoding="utf-8")
    (repo / "uncommitted.txt").write_text("private", encoding="utf-8")

    archive_path = tmp_path / "vnjb-src.tgz"
    assert package_kaggle_source.package_source(repo, archive_path) == commit

    with tarfile.open(archive_path) as archive:
        names = archive.getnames()
        assert "tracked.txt" in names
        assert ".git/HEAD" in names
        assert not any(name.startswith("data/raw_outputs") for name in names)
        assert not any(name.startswith("results/") for name in names)
        assert "uncommitted.txt" not in names
        assert not any(name.startswith(".git/hooks") for name in names)
        assert not any(name.startswith(".git/logs") for name in names)
        extract = tmp_path / "extract"
        extract.mkdir()
        archive.extractall(extract, filter="data")
    assert _git(extract, "rev-parse", "HEAD") == commit
    config = (extract / ".git/config").read_text(encoding="utf-8")
    assert "url =" not in config
    assert not (extract / ".git/FETCH_HEAD").exists()
    ignored = _git(extract, "check-ignore", "data/raw_outputs/shard.json")
    assert ignored == "data/raw_outputs/shard.json"
