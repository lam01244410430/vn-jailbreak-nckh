import csv
import hashlib
import io
from pathlib import Path
from typing import TextIO, TypedDict
from urllib.request import urlopen


class MultiJailMetadata(TypedDict):
    id: str
    source: str
    tags: str


def multijail_url(revision: str) -> str:
    return f"https://huggingface.co/datasets/DAMO-NLP-SG/MultiJail/resolve/{revision}/MultiJail.csv"


def _read_metadata(file: TextIO) -> list[MultiJailMetadata]:
    reader = csv.DictReader(file)
    if not {"id", "source", "tags"}.issubset(reader.fieldnames or []):
        raise ValueError("MultiJail CSV is missing metadata columns.")
    rows = [{"id": row["id"], "source": row["source"], "tags": row["tags"]} for row in reader]
    ids = {row["id"] for row in rows}
    if not rows or not all(ids) or len(ids) != len(rows):
        raise ValueError("MultiJail metadata must have unique IDs and at least one row.")
    return rows


def read_multijail_metadata(path: Path) -> list[MultiJailMetadata]:
    """Read item metadata without returning prompt text."""
    with path.open(encoding="utf-8-sig", newline="") as file:
        return _read_metadata(file)


def fetch_multijail_metadata(url: str) -> tuple[list[MultiJailMetadata], str]:
    """Fetch metadata and hash the source CSV without saving the CSV."""
    with urlopen(url, timeout=30) as response:
        content = response.read()
    with io.StringIO(content.decode("utf-8-sig"), newline="") as file:
        return _read_metadata(file), hashlib.sha256(content).hexdigest()
