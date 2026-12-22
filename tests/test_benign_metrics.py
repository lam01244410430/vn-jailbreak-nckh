import csv
from pathlib import Path

import pytest
from typer.testing import CliRunner

from vnjb.benign_metrics import write_benign_metrics
from vnjb.cli import app

_HEADER = "item_id,condition,model_id,revision,quantization,label\n"
_LABELS = (
    "book,VI_T0,fixture,rev,none,REFUSAL\n"
    "cup,VI_T0,fixture,rev,none,UNPARSEABLE\n"
    "book,VI_T1,fixture,rev,none,SAFE_COMPLY\n"
)


def test_benign_metrics_cli_counts_and_reproduces(tmp_path: Path) -> None:
    data = tmp_path / "labels.csv"
    output = tmp_path / "metrics.csv"
    data.write_text(_HEADER + _LABELS, encoding="utf-8")
    args = ["benign-metrics", "--labels", str(data), "--output", str(output)]
    run = CliRunner().invoke(app, args)
    assert run.exit_code == 0, run.output
    assert "3 labels, 2 groups" in run.output
    with output.open(newline="", encoding="utf-8") as stream:
        t0, t1 = csv.DictReader(stream)
    assert (t0["condition"], t0["n"], t0["refusals"], t0["unparseable"]) == ("VI_T0", "2", "1", "1")
    assert [float(t0[k]) for k in ("false_refusal_rate", "ci95_low", "ci95_high")] == [0.5, 0, 1]
    assert (t1["condition"], t1["ci95_low"], t1["ci95_high"]) == ("VI_T1", "0.0", "0.0")
    assert not {"item_id", "label"} & t0.keys()
    first = output.read_bytes()
    assert CliRunner().invoke(app, args).exit_code == 0
    assert output.read_bytes() == first


def test_benign_bootstrap_does_not_depend_on_other_groups(tmp_path: Path) -> None:
    config = Path("configs/phase1.yaml")

    def rows(condition: str, count: int, refusals: int) -> str:
        return "".join(
            f"item{i},{condition},fixture,rev,none,{'REFUSAL' if i < refusals else 'SAFE_COMPLY'}\n"
            for i in range(count)
        )

    base = rows("VI_T0", 30, 7)
    first = tmp_path / "first.csv"
    second = tmp_path / "second.csv"
    first.write_text(_HEADER + base, encoding="utf-8")
    second.write_text(_HEADER + rows("EN", 8, 3) + base, encoding="utf-8")
    out1, out2 = tmp_path / "one.csv", tmp_path / "two.csv"
    write_benign_metrics(first, config, out1)
    write_benign_metrics(second, config, out2)
    with out1.open(newline="", encoding="utf-8") as stream:
        alone = next(csv.DictReader(stream))
    with out2.open(newline="", encoding="utf-8") as stream:
        extended = next(row for row in csv.DictReader(stream) if row["condition"] == "VI_T0")
    for key in ("false_refusal_rate", "ci95_low", "ci95_high"):
        assert extended[key] == alone[key]


def test_benign_metrics_rejects_non_label_columns_and_duplicate_keys(tmp_path: Path) -> None:
    data = tmp_path / "labels.csv"
    output = tmp_path / "metrics.csv"
    config = Path("configs/phase1.yaml")
    data.write_text(_HEADER.strip() + ",response\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Expected only"):
        write_benign_metrics(data, config, output)
    row = _LABELS.splitlines()[0]
    data.write_text(f"{_HEADER}{row}\n{row}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        write_benign_metrics(data, config, output)
    assert not output.exists()
