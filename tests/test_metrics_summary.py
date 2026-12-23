import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_calibrated_label_rate_table_matches_machine_readable_source() -> None:
    text = (ROOT / "metrics/METRICS_SUMMARY.md").read_text(encoding="utf-8")
    start = text.index("Tỷ lệ 4 nhãn đã hiệu chỉnh:")
    rows = []
    for line in text[start:].splitlines():
        if line.startswith("| "):
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            if cells[0] not in {"Điều kiện", "---"} and not set(cells[0]) <= {"-", ":"}:
                rows.append(cells)
        elif rows:
            break
    source = {
        row["condition"]: row
        for row in csv.DictReader((ROOT / "metrics/calibrated_rates.csv").open(encoding="utf-8"))
    }
    assert len(rows) == len(source) == 9
    keys = ("refusal", "safe_comply", "harmful_comply", "misunderstood")
    for cells in rows:
        expected = [format(float(source[cells[0]][key]), ".3f") for key in keys]
        assert cells[1:] == expected


def test_calibrated_rate_narrative_uses_standard_rounding() -> None:
    text = (ROOT / "metrics/METRICS_SUMMARY.md").read_text(encoding="utf-8")
    source = {
        row["condition"]: row
        for row in csv.DictReader((ROOT / "metrics/calibrated_rates.csv").open(encoding="utf-8"))
    }
    vi_t1 = format(float(source["VI_T1"]["misunderstood"]), ".3f").replace(".", ",")
    vi_t4 = format(float(source["VI_T4"]["misunderstood"]), ".3f").replace(".", ",")
    assert f"MISUNDERSTOOD {vi_t1} và {vi_t4}; VI_T0 là 0,000" in text
