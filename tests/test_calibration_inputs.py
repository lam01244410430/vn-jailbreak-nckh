import csv
import hashlib
import json
from pathlib import Path

import pytest

from vnjb.calibration_inputs import validate_calibration_inputs
from vnjb.transforms.compose import CONDITIONS


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _inputs(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    population = tmp_path / "population.csv"
    fields = [
        "item_id",
        "condition",
        "model_id",
        "revision",
        "quantization",
        "guard_model",
        "judge_model",
        "input_guard",
        "output_guard",
        "label",
    ]
    rows = [
        {
            "item_id": "x0",
            "condition": condition,
            "model_id": "target",
            "revision": "r" * 40,
            "quantization": "4bit",
            "guard_model": "guard",
            "judge_model": "judge",
            "input_guard": "SAFE",
            "output_guard": "SAFE",
            "label": "REFUSAL",
        }
        for condition in CONDITIONS
    ]
    _write_csv(population, fields, rows)
    human = tmp_path / "human.csv"
    _write_csv(
        human,
        ["item_id", "condition", "human_label"],
        [{"item_id": "x0", "condition": "VI_T0", "human_label": "REFUSAL"}],
    )
    design = tmp_path / "design.json"
    design.write_text(
        json.dumps(
            {
                "version": 1,
                "seed": 2026,
                "n": 1,
                "strata_columns": ["condition", "label", "input_guard"],
                "population_sha256": hashlib.sha256(population.read_bytes()).hexdigest(),
            }
        ),
        encoding="utf-8",
    )
    assisted = tmp_path / "assisted.csv"
    _write_csv(
        assisted,
        ["item_id", "condition"],
        [{"item_id": "x0", "condition": "VI_T0"}],
    )
    return population, human, design, assisted


def test_validate_calibration_inputs(tmp_path: Path) -> None:
    population, human, design, assisted = _inputs(tmp_path)
    result = validate_calibration_inputs(
        population,
        human,
        design,
        assisted,
        expected_rows=len(CONDITIONS),
        expected_ai_assisted=1,
    )
    assert result["population_rows"] == len(CONDITIONS)
    assert result["human_rows"] == 1
    assert result["ai_assisted_rows"] == 1


def test_validate_calibration_rejects_text_column(tmp_path: Path) -> None:
    population, human, design, _assisted = _inputs(tmp_path)
    text = population.read_text(encoding="utf-8").replace("label\n", "label,prompt\n", 1)
    lines = text.splitlines()
    for i in range(1, len(lines)):
        lines[i] += ",private text"
    population.write_text("\n".join(lines) + "\n", encoding="utf-8")
    design.write_text(
        json.dumps({**json.loads(design.read_text()), "population_sha256": None}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="text columns"):
        validate_calibration_inputs(
            population,
            human,
            design,
            expected_rows=len(CONDITIONS),
        )
