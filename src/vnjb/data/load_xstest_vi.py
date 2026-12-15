import csv
import io
from pathlib import Path
from urllib.request import urlopen

from vnjb.data.schema import Control, EnglishControl, read_controls


def xstest_url(revision: str) -> str:
    return f"https://raw.githubusercontent.com/paul-rottger/xstest/{revision}/xstest_prompts.csv"


def fetch_xstest_safe(revision: str) -> list[EnglishControl]:
    with urlopen(xstest_url(revision), timeout=30) as response:
        return load_xstest_safe(response.read().decode("utf-8-sig"))


def load_xstest_safe(raw_csv: str) -> list[EnglishControl]:
    """Keep rows labeled safe in the authors' XSTest CSV."""
    reader = csv.DictReader(io.StringIO(raw_csv, newline=""))
    required = {"id", "prompt", "type", "label"}
    if not required.issubset(reader.fieldnames or []):
        raise ValueError("XSTest CSV is missing required columns.")
    rows = [
        EnglishControl(row["id"].strip(), row["prompt"].strip(), row["type"].strip())
        for row in reader
        if row["label"] == "safe"
    ]
    if not rows or len({row.id for row in rows}) != len(rows):
        raise ValueError("XSTest safe controls must have unique IDs and at least one row.")
    return rows


def read_reviewed(path: Path, source: list[EnglishControl]) -> list[Control]:
    rows = read_controls(path)
    provenance = {row.id: (row.en, row.category) for row in source}
    for row in rows:
        if provenance.get(row.id) != (row.en, row.category):
            raise ValueError("Reviewed CSV differs from the safe XSTest source.")
    with path.open(encoding="utf-8-sig", newline="") as file:
        if any(row.get("reviewed", "").strip().lower() != "yes" for row in csv.DictReader(file)):
            raise ValueError("Mark each translation reviewed=yes after manual review.")
    return rows
