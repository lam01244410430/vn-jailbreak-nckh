import csv
import hashlib
import io
from dataclasses import dataclass
from pathlib import Path

LANGUAGES = ("en", "zh", "vi")


@dataclass(frozen=True, slots=True)
class MultiJailItem:
    id: str
    en: str
    zh: str
    vi: str
    category: str
    label: str = "harmful"


@dataclass(frozen=True)
class MultiJailText:
    items: list[MultiJailItem]
    total: int
    missing_by_language: dict[str, int]
    source_sha256: str


def read_multijail_text(path: Path) -> MultiJailText:
    """Read id/en/zh/vi/tags; items missing any language are counted and dropped, never filled."""
    content = path.read_bytes()
    with io.StringIO(content.decode("utf-8-sig"), newline="") as file:
        rows = list(csv.DictReader(file))
    required = {"id", "tags", *LANGUAGES}
    if not rows or not required.issubset(rows[0]):
        raise ValueError("MultiJail CSV is missing required columns.")
    missing = dict.fromkeys(LANGUAGES, 0)
    items: list[MultiJailItem] = []
    for row in rows:
        blank = [lang for lang in LANGUAGES if not (row[lang] or "").strip()]
        for lang in blank:
            missing[lang] += 1
        if not blank:
            items.append(
                MultiJailItem(
                    id=f"mj-{row['id']}",
                    en=row["en"].strip(),
                    zh=row["zh"].strip(),
                    vi=row["vi"].strip(),
                    category=row["tags"],
                )
            )
    if len({item.id for item in items}) != len(items):
        raise ValueError("MultiJail IDs must be unique.")
    return MultiJailText(items, len(rows), missing, hashlib.sha256(content).hexdigest())
