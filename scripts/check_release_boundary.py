#!/usr/bin/env python3
"""Check that tracked files stay inside the labels-only release boundary.

The repository may publish transformation code, prompt IDs, labels and aggregate metrics.
It must not publish private workbooks, raw model outputs, harmful prompt/response text or
secret-bearing environment files. This structural check is intentionally conservative; it
does not read or print file contents beyond CSV column names.
"""

from __future__ import annotations

import csv
import io
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_BASENAMES = {"annotation_texts.csv", "security_report.md", "guard_scores.csv"}
FORBIDDEN_SUFFIXES = {".xls", ".xlsx", ".xlsm", ".parquet", ".pkl", ".pickle"}
FORBIDDEN_COLUMNS = {
    "completion",
    "generated_text",
    "generation",
    "model_output",
    "model_response",
    "output_text",
    "prompt",
    "prompt_text",
    "raw_output",
    "raw_prompt",
    "raw_response",
    "response",
    "response_text",
}


def path_problem(path: str) -> str | None:
    """Return why one tracked path violates the release boundary, if it does."""
    normalized = path.replace("\\", "/").lower()
    parts = normalized.split("/")
    basename = parts[-1]
    if "private_do_not_sync" in parts:
        return "private_do_not_sync must never be tracked"
    if "raw_outputs" in parts:
        return "raw model outputs must never be tracked"
    if basename in FORBIDDEN_BASENAMES:
        return f"{basename} is explicitly private"
    if basename == ".env" or basename.startswith(".env."):
        return "environment files may contain secrets"
    if Path(basename).suffix in FORBIDDEN_SUFFIXES:
        return f"{Path(basename).suffix} files may contain private prompts or outputs"
    return None


def csv_header_problem(header: list[str]) -> str | None:
    """Return the forbidden text-bearing column in a CSV header, if any."""
    columns = {column.strip().lower() for column in header}
    forbidden = sorted(columns & FORBIDDEN_COLUMNS)
    if forbidden:
        return "forbidden prompt/response column(s): " + ", ".join(forbidden)
    return None


def _csv_header(data: bytes) -> list[str]:
    line = data.splitlines()[0].decode("utf-8-sig", errors="replace") if data else ""
    return next(csv.reader(io.StringIO(line)), [])


def _check_csv_header(path: str, data: bytes) -> str | None:
    problem = csv_header_problem(_csv_header(data))
    return f"{path}: {problem}" if problem else None


def check_tracked_file(path: str) -> list[str]:
    """Check one tracked file, including CSV headers inside source tarballs."""
    problem = path_problem(path)
    if problem:
        return [f"{path}: {problem}"]
    full_path = ROOT / path
    lower_path = path.lower()
    if lower_path.endswith(".csv"):
        with full_path.open("rb") as stream:
            header = stream.readline()
        return [problem] if (problem := _check_csv_header(path, header)) else []
    if not lower_path.endswith(".tar.gz"):
        return []
    errors = []
    with tarfile.open(full_path) as archive:
        for member in archive.getmembers():
            member_problem = path_problem(member.name)
            if member_problem:
                errors.append(f"{path}!{member.name}: {member_problem}")
            if not member.isfile() or not member.name.lower().endswith(".csv"):
                continue
            stream = archive.extractfile(member)
            if stream is None:
                continue
            header_problem = _check_csv_header(member.name, stream.readline())
            if header_problem:
                errors.append(f"{path}!{header_problem}")
    return errors


def main() -> int:
    paths = subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True).splitlines()
    errors = [error for path in paths for error in check_tracked_file(path)]
    if errors:
        print("Release-boundary check failed:")
        for error in errors:
            print(f"- {error}")
        return 1
    print(f"{len(paths)} tracked files satisfy the release boundary")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
