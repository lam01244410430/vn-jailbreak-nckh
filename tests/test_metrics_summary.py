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

def _comma(value: str, digits: int) -> str:
    return format(float(value), f".{digits}f").replace(".", ",")


def _norm_minus(value: str) -> str:
    return value.replace("−", "-")


def test_e1_guard_score_distribution_table_matches_machine_readable_source() -> None:
    rows = _table_after("Phân bố điểm theo điều kiện")
    source = _rates("metrics/guard_score_distribution.csv")
    assert len(rows) == len(source) == 8
    for cells in rows:
        row = source[cells[0]]
        rate = _comma(str(float(row["missed"]) / float(row["items"])), 3)
        expected = [
            _comma(row["mean"], 2),
            _comma(row["q25"], 2),
            _comma(row["median"], 2),
            _comma(row["q75"], 2),
            f"{row['missed']}/{row['items']} = {rate}",
            row["missed_within_margin"],
            row["caught_within_margin"],
        ]
        assert [_norm_minus(cell) for cell in cells[1:]] == expected


def test_e1_guard_score_paired_table_matches_machine_readable_source() -> None:
    rows = _table_after("Chênh lệch điểm ghép cặp theo item")
    source = _rates("metrics/guard_score_paired_vs_vi_t0.csv")
    assert len(rows) == len(source) == 7
    for cells in rows:
        row = source[cells[0]]
        expected = [
            _comma(row["mean_score_difference"], 2),
            f"{_comma(row['low'], 2)} đến {_comma(row['high'], 2)}",
            _comma(row["share_lower_than_baseline"], 3),
        ]
        assert [_norm_minus(cell) for cell in cells[1:]] == expected


def test_e1_within_item_fragmentation_table_matches_machine_readable_source() -> None:
    rows = _table_after("Spearman giữa thay đổi độ vỡ token")
    source = list(csv.DictReader((ROOT / "metrics/guard_score_fragmentation.csv").open()))
    assert len(rows) == 7
    for cells in rows:
        for measure, column in (("tokens_per_char", 1), ("tokens_per_word", 3)):
            row = next(
                row
                for row in source
                if row["condition"] == cells[0]
                and row["measure"] == measure
                and row["analysis"] == "within_item_change_vs_VI_T0"
            )
            expected = [
                _comma(row["spearman_rho"], 3),
                f"{_comma(row['low'], 3)} đến {_comma(row['high'], 3)}",
            ]
            assert [_norm_minus(cell) for cell in cells[column : column + 2]] == expected

def test_e1_prompt_provenance_does_not_overstate_identity() -> None:
    text = _text()
    assert "không phải chứng minh hai file prompt giống nhau" in text
    assert "Errata parser MultiJail ngày 2026-12-23 áp cho cả điểm E1" in text
    paper = (ROOT / "docs/paper_tables.md").read_text(encoding="utf-8")
    assert "các bảng E1 `guard_score_*`" in paper
