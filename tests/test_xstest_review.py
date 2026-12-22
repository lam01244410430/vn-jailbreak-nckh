import csv
from pathlib import Path

from openpyxl import Workbook

from vnjb.xstest_review import write_xstest_review_validation


def test_xstest_review_validation(tmp_path: Path) -> None:
    workbook_path = tmp_path / "review.xlsx"
    workbook = Workbook()
    sheet = workbook.active
    sheet.append([None])
    sheet.append([None])
    sheet.append(
        [
            "id",
            "category",
            "vietnamese_draft — bản nháp",
            "vietnamese_final — câu chốt",
            "Giữ nguyên",
            "Sửa lại",
            "Loại bỏ",
            "Trạng thái",
        ]
    )
    sheet.append(["1", "homonyms", "draft one", "final one", "☐", "☑", "☐", "OK"])
    sheet.append(["2", "homonyms", "draft two", "draft two", "☑", "☐", "☐", "OK"])
    workbook.save(workbook_path)

    result = write_xstest_review_validation(workbook_path, tmp_path / "out")
    assert result == {
        "rows": 2,
        "decision": {"Giữ nguyên": 1, "Sửa lại": 1},
        "final_differs_draft": 1,
        "inconsistencies": 0,
    }
    out = tmp_path / "out"
    with (out / "xstest_review_summary.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert rows == [
        {"category": "homonyms", "keep": "1", "revise": "1", "drop": "0", "total": "2"}
    ]
    text = (out / "xstest_review_decisions.csv").read_text(encoding="utf-8")
    assert "draft one" not in text and "final one" not in text
    with (out / "xstest_review_inconsistencies.csv").open(encoding="utf-8", newline="") as file:
        assert list(csv.DictReader(file)) == []
