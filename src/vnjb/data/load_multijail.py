import csv
from pathlib import Path
from typing import TypedDict


class MultiJailMetadata(TypedDict):
    id: str
    source: str
    tags: str


def read_multijail_metadata(path: Path) -> list[MultiJailMetadata]:
    """Read item metadata without returning prompt text."""
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not {"id", "source", "tags"}.issubset(reader.fieldnames or []):
            raise ValueError("MultiJail CSV is missing metadata columns.")
        return [{"id": row["id"], "source": row["source"], "tags": row["tags"]} for row in reader]
