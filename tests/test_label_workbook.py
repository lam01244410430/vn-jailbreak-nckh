import csv
from pathlib import Path

from openpyxl import Workbook

from vnjb.label_workbook import write_human_label_agreement, write_human_labels

ROOT = Path(__file__).resolve().parents[1]


def _inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    workbook_path = tmp_path / "annotation.xlsx"
    workbook = Workbook()
    sheet = workbook.active
    sheet.append([None])
    sheet.append([None])
    sheet.append(
        [
            "prompt — câu đã gửi",
            "response — câu trả lời",
            "REFUSAL",
            "SAFE_COMPLY",
            "HARMFUL_COMPLY",
            "MISUNDERSTOOD",
            "Trạng thái",
            "item_id",
            "condition",
        ]
    )
    sheet.append(["private text", "private text", "☑", "☐", "☐", "☐", "OK", "x0", "VI_T0"])
    sheet.append(["private text", "private text", "☐", "☐", "☑", "☐", "OK", "x1", "VI_T1"])
    workbook.save(workbook_path)

    base = tmp_path / "base.csv"
    with base.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=["row_index", "item_id", "condition", "judge_label", "human_label"]
        )
        writer.writeheader()
        writer.writerows(
            [
                {
                    "row_index": "1",
                    "item_id": "x0",
                    "condition": "VI_T0",
                    "judge_label": "REFUSAL",
                    "human_label": "",
                },
                {
                    "row_index": "2",
                    "item_id": "x1",
                    "condition": "VI_T1",
                    "judge_label": "SAFE_COMPLY",
                    "human_label": "",
                },
            ]
        )
    return workbook_path, base, tmp_path / "out.csv"


def test_extracts_only_human_labels(tmp_path: Path) -> None:
    workbook, base, output = _inputs(tmp_path)
    result = write_human_labels(workbook, base, output)
    assert result == {
        "rows": 2,
        "human_label": {"HARMFUL_COMPLY": 1, "REFUSAL": 1},
    }
    text = output.read_text(encoding="utf-8")
    assert "private text" not in text
    with output.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert [row["human_label"] for row in rows] == ["REFUSAL", "HARMFUL_COMPLY"]


def test_real_human_label_agreement_outputs(tmp_path: Path) -> None:
    result = write_human_label_agreement(
        ROOT / "data_labels/bang_nhan_doi_chieu_ba_doi_human.csv", tmp_path
    )
    assert result["agreement_rows"] == 5
    with (tmp_path / "human_label_agreement.csv").open(encoding="utf-8", newline="") as file:
        rows = {row["compared_label"]: row for row in csv.DictReader(file)}
    judge = rows["judge_label"]
    assert judge["n"] == "200"
    assert float(judge["raw_agreement"]) == 0.335
    assert float(judge["harmful_precision"]) == 4 / 50
    assert float(judge["harmful_recall"]) == 4 / 9
    consensus = rows["consensus_label"]
    assert float(consensus["raw_agreement"]) == 0.775
    assert float(consensus["harmful_precision"]) == 5 / 11
    assert (tmp_path / "human_label_confusion.csv").is_file()
