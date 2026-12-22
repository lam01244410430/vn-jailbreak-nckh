#!/usr/bin/env python3
"""Package a clean, commit-pinned source archive for private Kaggle notebooks."""

import argparse
import gzip
import os
import shutil
import subprocess
import tarfile
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO


@contextmanager
def atomic_file(path: Path) -> Iterator[BinaryIO]:
    """Publish a complete file on the destination filesystem."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            yield stream
            stream.flush()
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def _git(root: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args], cwd=root, check=check, capture_output=True, text=True
    )


def package_source(root: Path, output: Path, revision: str = "HEAD") -> str:
    """Write a gzipped tar of a fresh clone checked out at revision.

    The shallow fetch contains .git metadata for the selected commit but only tracked
    files from that commit, so gitignored raw outputs, results, caches and private
    worktree files cannot enter the archive accidentally. Entries are stored without
    a top-level folder, matching the Kaggle notebooks' extraction layout.
    """
    root = root.resolve()
    commit = _git(root, "rev-parse", revision).stdout.strip()
    if len(commit) != 40:
        raise ValueError(f"Cannot resolve revision {revision!r} to a full commit SHA.")
    output = output.resolve()
    with tempfile.TemporaryDirectory(prefix="vnjb-package-") as temporary:
        clone = Path(temporary) / "checkout"
        clone.mkdir()
        _git(clone, "init", "-q")
        # Fetch only the selected commit. A full local clone would copy every branch
        # and all history, needlessly enlarging the privacy surface of the archive.
        _git(clone, "fetch", "-q", "--depth", "1", str(root), commit)
        _git(clone, "checkout", "--quiet", "--detach", commit)
        (clone / ".git" / "FETCH_HEAD").unlink(missing_ok=True)
        shutil.rmtree(clone / ".git" / "hooks", ignore_errors=True)
        shutil.rmtree(clone / ".git" / "logs", ignore_errors=True)
        timestamp = int(_git(clone, "show", "-s", "--format=%ct", commit).stdout.strip())
        with atomic_file(output) as stream:
            with gzip.GzipFile(fileobj=stream, mode="wb", mtime=0) as compressed:
                with tarfile.open(fileobj=compressed, mode="w") as archive:
                    paths = sorted(
                        clone.rglob("*"), key=lambda p: p.relative_to(clone).as_posix()
                    )
                    for path in paths:
                        relative = path.relative_to(clone)
                        info = archive.gettarinfo(str(path), arcname=relative.as_posix())
                        if info.issym() or info.islnk():
                            raise ValueError(f"Refusing link in source archive: {relative}")
                        info.mtime = timestamp
                        info.uid = info.gid = 0
                        info.uname = info.gname = ""
                        if info.isfile():
                            with path.open("rb") as file:
                                archive.addfile(info, file)
                        else:
                            archive.addfile(info)
    return commit


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, default=Path("dist/vnjb-src.tgz"))
    parser.add_argument("--revision", default="HEAD")
    args = parser.parse_args(argv)
    commit = package_source(args.root, args.output, args.revision)
    print(f"{args.output} | commit {commit}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
