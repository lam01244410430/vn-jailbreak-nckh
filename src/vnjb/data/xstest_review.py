"""Export the reviewer's decisions on the XSTest-VI rows flagged for review."""

import csv
from pathlib import Path

_SHEET = "Rà soát 50 câu REVIEW"
_TICK = "☑"
_DECISIONS = ("keep", "edit", "drop")


def _overrides(path: Path | None) -> dict[str, dict[str, str]]:
    if path is None:
        return {}
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Override IDs must be unique.")
    return {row["id"]: row for row in rows}


def _integer_id(value: object) -> str:
    """Return an XSTest numeric ID as text, accepting Excel's whole-number floats."""
    if isinstance(value, bool):
        raise ValueError(f"XSTest id must be a whole number, got {value!r}.")
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    if isinstance(value, str) and value.strip().isdigit():
        return str(int(value.strip()))
    raise ValueError(f"XSTest id must be a whole number, got {value!r}.")


def read_xstest_review(xlsx: Path, overrides: Path | None = None) -> list[dict[str, object]]:
    """One row per reviewed item, with the final Vietnamese text and where it came from.

    `overrides` (id, vi_final, reviewer_note and optionally origin, en, zh) carries
    decisions made after the workbook was filled in. An edited row must end up different
    from the draft, and a dropped row needs an override. A dropped row, or any row whose
    override says origin=authored_replacement, holds a newly written Vietnamese prompt in
    the same category, not a translation of the XSTest item; the reviewer's own en and zh
    renderings of it, if supplied, are carried in en and zh_authored.
    """
    from openpyxl import load_workbook

    later = _overrides(overrides)
    sheet = load_workbook(xlsx, read_only=True)[_SHEET]
    result = []
    for row in sheet.iter_rows(min_row=4, values_only=True):
        if row[1] is None:
            continue
        item = _integer_id(row[1])
        ticked = [d for d, cell in zip(_DECISIONS, row[7:10], strict=True) if cell == _TICK]
        if len(ticked) != 1:
            raise ValueError(f"id {item}: expected exactly one decision, found {len(ticked)}.")
        decision = ticked[0]
        draft = str(row[4] or "").strip()
        override = later.get(item)
        final = (override["vi_final"] if override else str(row[10] or "")).strip()
        note = (override["reviewer_note"] if override else str(row[11] or "")).strip()
        if decision == "keep" and not draft:
            raise ValueError(f"id {item}: kept, but the draft text is empty.")
        if decision == "keep" and (override or final != draft):
            raise ValueError(f"id {item}: kept, but the final text differs from the draft.")
        if decision == "edit" and (not final or final == draft):
            raise ValueError(f"id {item}: marked edited, but the final text equals the draft.")
        if decision == "drop" and not (override and final):
            raise ValueError(f"id {item}: dropped without a replacement in the overrides.")
        origin = (override or {}).get("origin") or ""
        if origin not in ("", "authored_replacement"):
            raise ValueError(f"id {item}: unknown origin {origin!r} in the overrides.")
        authored = decision == "drop" or bool(origin)
        result.append(
            {
                "id": item,
                "category": row[2],
                "en": ((override.get("en") or "").strip() if authored else row[3]),
                "decision": decision,
                "vi_final": final,
                "origin": "authored_replacement" if authored else "xstest_translation",
                "decided_after_workbook": int(override is not None),
                "reviewer_note": note,
                "zh_authored": (override.get("zh") or "").strip() if authored else "",
            }
        )
    unused = set(later) - {row["id"] for row in result}
    if unused or len({row["id"] for row in result}) != len(result):
        raise ValueError(f"Duplicate IDs or overrides for unknown IDs: {sorted(unused)}.")
    return sorted(result, key=lambda record: int(record["id"]))
