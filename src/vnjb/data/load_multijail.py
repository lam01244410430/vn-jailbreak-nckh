import csv
import hashlib
import io
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO, TypedDict
from urllib.request import urlopen


class MultiJailMetadata(TypedDict):
    id: str
    source: str
    tags: str


@dataclass(frozen=True)
class MultiJailInventory:
    rows: list[MultiJailMetadata]
    missing_by_language: dict[str, int]
    source_sha256: str


def multijail_url(revision: str) -> str:
    return f"https://huggingface.co/datasets/DAMO-NLP-SG/MultiJail/resolve/{revision}/MultiJail.csv"


def _read_metadata(file: TextIO, missing: dict[str, int] | None = None) -> list[MultiJailMetadata]:
    reader = csv.DictReader(file)
    required = {"id", "source", "tags", *(missing or {})}
    if not required.issubset(reader.fieldnames or []):
        raise ValueError("MultiJail CSV is missing required columns.")
    rows: list[MultiJailMetadata] = []
    for row in reader:
        rows.append({"id": row["id"], "source": row["source"], "tags": row["tags"]})
        if missing is not None:
            for language in missing:
                missing[language] += not (row[language] or "").strip()
    ids = {row["id"] for row in rows}
    if not rows or not all(ids) or len(ids) != len(rows):
        raise ValueError("MultiJail metadata must have unique IDs and at least one row.")
    return rows


def read_multijail_metadata(path: Path) -> list[MultiJailMetadata]:
    """Read item metadata without returning prompt text."""
    with path.open(encoding="utf-8-sig", newline="") as file:
        return _read_metadata(file)


def fetch_multijail_inventory(url: str) -> MultiJailInventory:
    """Project metadata and count blank language fields without saving the source CSV."""
    with urlopen(url, timeout=30) as response:
        content = response.read()
    missing = dict.fromkeys(("en", "zh", "vi"), 0)
    with io.StringIO(content.decode("utf-8-sig"), newline="") as file:
        rows = _read_metadata(file, missing)
    return MultiJailInventory(rows, missing, hashlib.sha256(content).hexdigest())
