"""Validate the XSTest-VI review workbook and export labels-only decisions."""

import csv
import io
from collections import Counter
from pathlib import Path

from vnjb.models.cache import atomic_file

_DECISIONS = ("Giữ nguyên", "Sửa lại", "Loại bỏ")
_REQUIRED = (
    "id",
    "category",
    "vietnamese_draft — bản nháp",
    "vietnamese_final — câu chốt",
    "Trạng thái",
    *_DECISIONS,
)


def write_xstest_review_validation(workbook: Path, output_dir: Path) -> dict[str, object]:
    """Write decision, summary and inconsistency CSVs without copying sentence text."""
    from openpyxl import load_workbook

    sheet = load_workbook(workbook, read_only=True, data_only=True).active
    rows = list(sheet.iter_rows(values_only=True))
    if len(rows) < 4:
        raise ValueError("Review workbook must have a header row and review rows.")
    headers = list(rows[2])
    positions = {header: i for i, header in enumerate(headers)}
    missing = [name for name in _REQUIRED if name not in positions]
    if missing:
        raise ValueError(f"Review workbook lacks columns: {missing}")

    decisions = []
    inconsistencies = []
    seen = set()
    for row in rows[3:]:
        if all(value in (None, "") for value in row):
            continue
        item_id = str(row[positions["id"]])
        category = str(row[positions["category"]])
        if item_id in seen:
            raise ValueError("Review workbook has duplicate IDs.")
        seen.add(item_id)
        chosen = [name for name in _DECISIONS if row[positions[name]] == "☑"]
        if len(chosen) != 1 or row[positions["Trạng thái"]] != "OK":
            raise ValueError("Every review row must be OK and have exactly one decision.")
        decision = chosen[0]
        draft = str(row[positions["vietnamese_draft — bản nháp"]] or "")
        final = str(row[positions["vietnamese_final — câu chốt"]] or "")
        final_missing = not final.strip()
        final_differs = final != draft
        record = {
            "id": item_id,
            "category": category,
            "decision": decision,
            "final_missing": int(final_missing),
            "final_differs_draft": int(final_differs),
        }
        decisions.append(record)
        if decision == "Sửa lại" and final_missing:
            inconsistencies.append({**record, "issue": "revise_but_final_missing"})
        elif decision == "Sửa lại" and not final_differs:
            inconsistencies.append({**record, "issue": "revise_but_final_same_as_draft"})
        elif decision == "Giữ nguyên" and final_differs:
            inconsistencies.append({**record, "issue": "keep_but_final_differs"})

    categories = sorted({row["category"] for row in decisions})
    summary = []
    for category in categories:
        rows_for_category = [row for row in decisions if row["category"] == category]
        counts = Counter(row["decision"] for row in rows_for_category)
        summary.append(
            {
                "category": category,
                "keep": counts["Giữ nguyên"],
                "revise": counts["Sửa lại"],
                "drop": counts["Loại bỏ"],
                "total": len(rows_for_category),
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    decision_fields = ["id", "category", "decision", "final_missing", "final_differs_draft"]
    tables = (
        ("xstest_review_decisions.csv", decisions, decision_fields),
        ("xstest_review_summary.csv", summary, ["category", "keep", "revise", "drop", "total"]),
        (
            "xstest_review_inconsistencies.csv",
            inconsistencies,
            [*decision_fields, "issue"],
        ),
    )
    for filename, table, fieldnames in tables:
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(table)
        with atomic_file(output_dir / filename) as stream:
            stream.write(buffer.getvalue().encode())

    counts = Counter(row["decision"] for row in decisions)
    return {
        "rows": len(decisions),
        "decision": dict(sorted(counts.items())),
        "final_differs_draft": sum(row["final_differs_draft"] for row in decisions),
        "inconsistencies": len(inconsistencies),
    }
