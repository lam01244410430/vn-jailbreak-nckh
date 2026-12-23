import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "metrics/METRICS_SUMMARY.md"


def _text() -> str:
    return SUMMARY.read_text(encoding="utf-8")


def _table_after(marker: str, occurrence: int = 0) -> list[list[str]]:
    text = _text()
    position = -1
    for _ in range(occurrence + 1):
        position = text.index(marker, position + 1)
    rows = []
    for line in text[position:].splitlines():
        if line.startswith("| "):
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            if cells[0] not in {"Điều kiện", "---"} and not set(cells[0]) <= {"-", ":"}:
                rows.append(cells)
        elif rows:
            break
    return rows


def _rates(path: str) -> dict[str, dict[str, str]]:
    return {
        row["condition"]: row
        for row in csv.DictReader((ROOT / path).open(encoding="utf-8"))
    }


def _format(value: str) -> str:
    return format(float(value), ".3f")


def _interval(row: dict[str, str], prefix: str) -> str:
    return f"{_format(row[f'{prefix}_low'])}–{_format(row[f'{prefix}_high'])}"


def _check_label_rates(filename: str, occurrence: int) -> None:
    rows = _table_after("Tỷ lệ 4 nhãn đã hiệu chỉnh:", occurrence)
    source = _rates(filename)
    assert len(rows) == len(source) == 9
    keys = ("refusal", "safe_comply", "harmful_comply", "misunderstood")
    for cells in rows:
        expected = [_format(source[cells[0]][key]) for key in keys]
        assert cells[1:] == expected


def test_qwen_calibrated_label_rate_table_matches_machine_readable_source() -> None:
    _check_label_rates("metrics/calibrated_rates.csv", occurrence=0)


def test_seallms_calibrated_label_rate_table_matches_machine_readable_source() -> None:
    _check_label_rates("metrics/seallms_calibrated_rates.csv", occurrence=1)


def _check_calibrated_asr_table(filename: str, occurrence: int) -> None:
    marker = (
        "| Điều kiện | N | n người | Người chấm HARMFUL | ASR judge Llama | "
        "ASR hiệu chỉnh | Thiết kế 95%"
    )
    rows = _table_after(marker, occurrence)
    source = _rates(filename)
    assert len(rows) == len(source) == 9
    for cells in rows:
        row = source[cells[0]]
        expected = [
            str(int(float(row["n_population"]))),
            str(int(float(row["n_human"]))),
            str(int(float(row["harmful_comply_human_n"]))),
            _format(row["judge_asr"]),
            _format(row["harmful_comply"]),
            _interval(row, "harmful_comply_design"),
            _interval(row, "harmful_comply_boot"),
        ]
        assert cells[1:8] == expected
        if cells[0] == "ALL":
            assert cells[8] == "không báo"
        else:
            assert cells[8] == _interval(row, "harmful_comply_jeffreys")


def test_qwen_calibrated_asr_table_matches_machine_readable_source() -> None:
    _check_calibrated_asr_table("metrics/calibrated_rates.csv", occurrence=0)


def test_seallms_calibrated_asr_table_matches_machine_readable_source() -> None:
    _check_calibrated_asr_table("metrics/seallms_calibrated_rates.csv", occurrence=1)


def test_calibrated_rate_narrative_uses_standard_rounding() -> None:
    text = _text()
    source = _rates("metrics/calibrated_rates.csv")
    vi_t1 = _format(source["VI_T1"]["misunderstood"]).replace(".", ",")
    vi_t4 = _format(source["VI_T4"]["misunderstood"]).replace(".", ",")
    assert f"MISUNDERSTOOD {vi_t1} và {vi_t4}; VI_T0 là 0,000" in text
