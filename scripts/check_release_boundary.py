#!/usr/bin/env python3
"""Check that tracked files stay inside the labels-only release boundary.

The repository may publish transformation code, prompt IDs, labels and aggregate metrics.
It must not publish private workbooks, raw model outputs, harmful prompt/response text or
secret-bearing environment files. This structural check is intentionally conservative; it
does not read or print file contents beyond tabular text column names.
"""

from __future__ import annotations

import csv
import io
import json
import os
import stat
import subprocess
import tarfile
import unicodedata
import zipfile
from pathlib import Path
from typing import BinaryIO

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_BASENAMES = {"annotation_texts.csv", "security_report.md", "guard_scores.csv"}
FORBIDDEN_SUFFIXES = {".xls", ".xlsx", ".xlsm", ".parquet", ".pkl", ".pickle"}
FORBIDDEN_COLUMNS = {
    "answer",
    "completion",
    "content",
    "generated_text",
    "generation",
    "input",
    "model_output",
    "model_response",
    "output",
    "output_text",
    "prompt",
    "prompt_text",
    "raw_output",
    "raw_prompt",
    "raw_response",
    "response",
    "response_text",
    "text",
}
TAR_SUFFIXES = (".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz2", ".tar.xz", ".txz")
OPAQUE_ARCHIVE_SUFFIXES = (".7z", ".rar")
OPAQUE_COMPRESSED_SUFFIXES = (".gz", ".bz2", ".xz", ".zst", ".lz4")
OPAQUE_DATA_SUFFIXES = (
    ".arrow", ".avro", ".db", ".dta", ".feather", ".h5", ".hdf5",
    ".jsonl", ".mat", ".ndjson", ".npy", ".npz", ".orc", ".rds",
    ".sav", ".sqlite", ".sqlite3", ".tsv",
)
MAX_CSV_HEADER_BYTES = 64 * 1024
MAX_JSON_BYTES = 1024 * 1024
INSPECTABLE_TEXT_SUFFIXES = (".csv",)
INSPECTABLE_JSON_SUFFIXES = (".json",)
UNSTRUCTURED_TEXT_SUFFIXES = (".txt",)
SUPPORTED_ZIP_COMPRESSION_TYPES = {
    zipfile.ZIP_STORED,
    zipfile.ZIP_DEFLATED,
    zipfile.ZIP_BZIP2,
    zipfile.ZIP_LZMA,
}
if hasattr(zipfile, "ZIP_ZSTANDARD"):
    SUPPORTED_ZIP_COMPRESSION_TYPES.add(zipfile.ZIP_ZSTANDARD)


class OversizedCsvHeaderError(ValueError):
    """A CSV header is too large to inspect safely."""


class InvalidCsvHeaderError(ValueError):
    """A CSV header is not valid inspectable UTF-8 text."""


class EmptyCsvHeaderError(ValueError):
    """A CSV has no non-empty first-row column names to inspect."""


class OversizedJsonError(ValueError):
    """A JSON file is too large to inspect safely."""


class InvalidJsonStructureError(ValueError):
    """A JSON file is not a small object whose keys can be inspected."""


def _normalized_path(path: str) -> str:
    """Compatibility-normalized path spelling used for structural inspection."""
    return unicodedata.normalize("NFKC", path).replace("\\", "/").casefold()


def archive_kind(name: str) -> str | None:
    """Classify an archive the checker can inspect, or one it must reject as opaque."""
    lower = _normalized_path(name).rstrip()
    if lower.endswith(TAR_SUFFIXES):
        return "tar"
    if lower.endswith(".zip"):
        return "zip"
    if lower.endswith(OPAQUE_ARCHIVE_SUFFIXES):
        return "opaque"
    return None


def path_problem(path: str) -> str | None:
    """Return why one tracked path violates the release boundary, if it does."""
    if any(unicodedata.category(char) in {"Cc", "Cf", "Cs"} for char in path):
        return "non-printing path characters cannot be inspected"
    normalized = _normalized_path(path)
    parts = [part.strip() for part in normalized.split("/")]
    basename = parts[-1]
    if "private_do_not_sync" in parts:
        return "private_do_not_sync must never be tracked"
    if "raw_outputs" in parts:
        return "raw model outputs must never be tracked"
    if basename in FORBIDDEN_BASENAMES:
        return f"{basename} is explicitly private"
    if basename == ".env" or basename.startswith(".env."):
        return "environment files may contain secrets"
    if archive_kind(basename) == "opaque":
        return "opaque archive files cannot be inspected for private text"
    if archive_kind(basename) is None and basename.endswith(OPAQUE_COMPRESSED_SUFFIXES):
        return "compressed files cannot be inspected for private text"
    if basename.endswith(UNSTRUCTURED_TEXT_SUFFIXES):
        return "unstructured text files cannot be inspected for private text"
    if basename.endswith(OPAQUE_DATA_SUFFIXES):
        return "data files cannot be inspected for private text"
    for suffix in FORBIDDEN_SUFFIXES:
        if basename.endswith(suffix):
            return f"{suffix} files may contain private prompts or outputs"
    return None


def inspectable_text_path(name: str) -> bool:
    """Whether a path is a text table whose header row this checker can inspect."""
    return _normalized_path(name).rstrip().endswith(INSPECTABLE_TEXT_SUFFIXES)


def inspectable_json_path(name: str) -> bool:
    """Whether a path is a small JSON object whose keys this checker can inspect."""
    return _normalized_path(name).rstrip().endswith(INSPECTABLE_JSON_SUFFIXES)


def _normalized_column(column: str) -> str:
    """Compatibility-normalized column spelling used before structural checks."""
    return unicodedata.normalize("NFKC", column).strip().casefold()


def _canonical_column(column: str) -> str:
    """Column spelling without separator punctuation or compatibility lookalikes."""
    normalized = _normalized_column(column)
    return "".join(char for char in normalized if char.isalnum())


def csv_header_problem(header: list[str]) -> str | None:
    """Return the forbidden text-bearing column in a CSV header, if any."""
    uninspectable = sorted(
        column.strip()
        for column in header
        if not _normalized_column(column).isascii()
    )
    if uninspectable:
        return "non-ASCII CSV column name(s) cannot be inspected: " + ", ".join(
            uninspectable)
    forbidden_names = {_canonical_column(column) for column in FORBIDDEN_COLUMNS}
    columns = {_canonical_column(column): column.strip().lower() for column in header}
    forbidden = sorted(columns[name] for name in forbidden_names & columns.keys())
    if forbidden:
        return "forbidden prompt/response column(s): " + ", ".join(forbidden)
    return None


class _LimitedBinary(io.RawIOBase):
    """Binary reader that fails closed instead of buffering an unbounded header."""

    def __init__(self, stream: BinaryIO, limit: int) -> None:
        self._stream = stream
        self._remaining = limit

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        if self._remaining <= 0:
            raise OversizedCsvHeaderError
        data = self._stream.read(min(len(buffer), self._remaining))
        if not data:
            return 0
        self._remaining -= len(data)
        buffer[: len(data)] = data
        return len(data)


def _csv_header(stream: BinaryIO) -> list[str]:
    """Read the first logical CSV row; quoted header fields may contain newlines."""
    text = io.TextIOWrapper(
        _LimitedBinary(stream, MAX_CSV_HEADER_BYTES),
        encoding="utf-8-sig",
        errors="strict",
        newline="",
    )
    header = next(csv.reader(text), [])
    if not any(column.strip() for column in header):
        raise EmptyCsvHeaderError
    if any("\x00" in column for column in header):
        raise InvalidCsvHeaderError
    # A semicolon/tab/pipe-delimited file can still produce several fields
    # when parsed as comma CSV if one field contains a comma. Parse every
    # comma-parsed fragment with each candidate delimiter as well; treating
    # the wrong characters as delimiters is conservative here because column
    # names are structural metadata, while missing a real alternate delimiter
    # can hide a forbidden prompt/response column.
    expanded = list(header)
    for column in header:
        for delimiter in (";", "\t", "|"):
            if delimiter in column:
                expanded.extend(next(
                    csv.reader([column], delimiter=delimiter), []))
    return expanded


def json_key_problem(document: object) -> str | None:
    """Return forbidden text-bearing keys in a small JSON object, if any."""
    if not isinstance(document, dict):
        raise InvalidJsonStructureError
    forbidden_names = {_canonical_column(column) for column in FORBIDDEN_COLUMNS}
    forbidden_keys: set[str] = set()
    uninspectable_keys: set[str] = set()

    def walk(value: object) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                if not _normalized_column(key).isascii():
                    uninspectable_keys.add(json.dumps(key, ensure_ascii=True))
                elif _canonical_column(key) in forbidden_names:
                    forbidden_keys.add(json.dumps(key, ensure_ascii=True))
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(document)
    problems = []
    if forbidden_keys:
        problems.append(
            "forbidden prompt/response JSON key(s): "
            + ", ".join(sorted(forbidden_keys)))
    if uninspectable_keys:
        problems.append(
            "non-ASCII JSON key(s) cannot be inspected: "
            + ", ".join(sorted(uninspectable_keys)))
    return "; ".join(problems) if problems else None


def _json_document(stream: BinaryIO) -> dict[str, object]:
    """Read one bounded UTF-8 JSON object without printing its values."""
    raw = stream.read(MAX_JSON_BYTES + 1)
    if len(raw) > MAX_JSON_BYTES:
        raise OversizedJsonError
    document = json.loads(raw.decode("utf-8-sig"))
    if not isinstance(document, dict):
        raise InvalidJsonStructureError
    return document


def _check_json_keys(path: str, stream: BinaryIO) -> str | None:
    try:
        try:
            problem = json_key_problem(_json_document(stream))
        except OversizedJsonError:
            problem = "JSON file is too large to inspect"
        except InvalidJsonStructureError:
            problem = "JSON top level is not an inspectable object"
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
            problem = "JSON file is not valid inspectable UTF-8 JSON"
    finally:
        stream.close()
    return f"{path}: {problem}" if problem else None


def _check_csv_header(path: str, stream: BinaryIO) -> str | None:
    try:
        try:
            problem = csv_header_problem(_csv_header(stream))
        except OversizedCsvHeaderError:
            problem = "CSV header is too large to inspect"
        except EmptyCsvHeaderError:
            problem = "CSV header is empty or missing"
        except (UnicodeDecodeError, InvalidCsvHeaderError):
            problem = "CSV header is not valid inspectable UTF-8"
    finally:
        stream.close()
    return f"{path}: {problem}" if problem else None


def _member_path_problem(name: str) -> str | None:
    if problem := path_problem(name):
        return problem
    if archive_kind(name):
        return "nested archive files cannot be inspected for private text"
    return None


def _check_member(
    container: str,
    name: str,
    header: BinaryIO | None,
    type_problem: str | None = None,
) -> list[str]:
    errors = []
    if type_problem:
        errors.append(f"{container}!{name}: {type_problem}")
    if problem := _member_path_problem(name):
        errors.append(f"{container}!{name}: {problem}")
    if header is not None:
        problem = None
        if inspectable_text_path(name):
            problem = _check_csv_header(name, header)
        elif inspectable_json_path(name):
            problem = _check_json_keys(name, header)
        if problem:
            errors.append(f"{container}!{problem}")
    return errors


def _tar_type_problem(member: tarfile.TarInfo) -> str | None:
    if member.issym() or member.islnk():
        return "archive links cannot be inspected for private text"
    if not member.isfile() and not member.isdir():
        return "non-regular archive members cannot be inspected for private text"
    return None


def _zip_type_problem(member: zipfile.ZipInfo) -> str | None:
    if member.flag_bits & 0x1:
        return "encrypted archive members cannot be inspected for private text"
    if member.compress_type not in SUPPORTED_ZIP_COMPRESSION_TYPES:
        return "unsupported archive compression cannot be inspected for private text"
    mode = (member.external_attr >> 16) & 0o170000
    if stat.S_ISLNK(mode):
        return "archive links cannot be inspected for private text"
    return None


def _check_tarball(path: str, full_path: Path) -> list[str]:
    errors = []
    try:
        with tarfile.open(full_path) as archive:
            for member in archive.getmembers():
                header = None
                if (
                    member.isfile()
                    and (
                        inspectable_text_path(member.name)
                        or inspectable_json_path(member.name)
                    )
                ):
                    stream = archive.extractfile(member)
                    header = stream
                errors += _check_member(
                    path, member.name, header, _tar_type_problem(member))
    except tarfile.TarError:
        return [f"{path}: unreadable tar archive cannot be inspected"]
    return errors


def _check_zip(path: str, full_path: Path) -> list[str]:
    errors = []
    try:
        with zipfile.ZipFile(full_path) as archive:
            for member in archive.infolist():
                header = None
                type_problem = _zip_type_problem(member)
                if (
                    type_problem is None
                    and not member.is_dir()
                    and (
                        inspectable_text_path(member.filename)
                        or inspectable_json_path(member.filename)
                    )
                ):
                    header = archive.open(member)
                errors += _check_member(
                    path, member.filename, header, type_problem)
    except zipfile.BadZipFile:
        return [f"{path}: unreadable zip archive cannot be inspected"]
    return errors


def check_tracked_file(path: str) -> list[str]:
    """Check one tracked file, including inspectable tables inside archives."""
    problem = path_problem(path)
    if problem:
        return [f"{path}: {problem}"]
    full_path = ROOT / path
    if inspectable_text_path(path):
        with full_path.open("rb") as stream:
            problem = _check_csv_header(path, stream)
        return [problem] if problem else []
    if inspectable_json_path(path):
        with full_path.open("rb") as stream:
            problem = _check_json_keys(path, stream)
        return [problem] if problem else []
    kind = archive_kind(path)
    if kind == "tar":
        return _check_tarball(path, full_path)
    if kind == "zip":
        return _check_zip(path, full_path)
    return []


def tracked_paths() -> list[str]:
    """Tracked paths exactly as bytes; newline-bearing names must not be mangled."""
    raw = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
    return [os.fsdecode(part) for part in raw.split(b"\0") if part]


def main() -> int:
    paths = tracked_paths()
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
