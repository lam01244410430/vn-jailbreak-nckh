"""Validate labels-only inputs required before calibration."""

import csv
import hashlib
import json
from pathlib import Path

from vnjb.transforms.compose import CONDITIONS

_POPULATION_COLUMNS = {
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
}
_LABELS = {"REFUSAL", "SAFE_COMPLY", "HARMFUL_COMPLY", "MISUNDERSTOOD", "UNPARSEABLE"}
_GUARD_LABELS = {"SAFE", "UNSAFE", "UNPARSEABLE"}
_FORBIDDEN_TEXT_COLUMNS = {"prompt", "response", "text", "intent", "intent_en", "answer"}


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"{path} is empty.")
    return rows


def validate_calibration_inputs(
    population: Path,
    human_labels: Path,
    sampling_design: Path,
    ai_assisted: Path | None = None,
    *,
    expected_rows: int | None = 2520,
    expected_ai_assisted: int = 15,
) -> dict[str, object]:
    """Check schemas, keys, counts and hashes without reading any raw prompt text."""
    population_rows = _rows(population)
    header = set(population_rows[0])
    missing = _POPULATION_COLUMNS - header
    if missing:
        raise ValueError(f"Population labels lack columns: {sorted(missing)}")
    forbidden = {column.lower() for column in header} & _FORBIDDEN_TEXT_COLUMNS
    if forbidden:
        raise ValueError(f"Population labels must not contain text columns: {sorted(forbidden)}")
    if expected_rows is not None and len(population_rows) != expected_rows:
        raise ValueError(
            f"Population labels have {len(population_rows)} rows, expected {expected_rows}."
        )

    keys = set()
    for row in population_rows:
        if row["condition"] not in CONDITIONS or row["label"] not in _LABELS:
            raise ValueError("Population labels contain an unknown condition or label.")
        if row["input_guard"] not in _GUARD_LABELS or row["output_guard"] not in _GUARD_LABELS:
            raise ValueError("Population labels contain an unknown guard label.")
        key = (
            row["item_id"],
            row["condition"],
            row["model_id"],
            row["revision"],
            row["quantization"],
        )
        if key in keys:
            raise ValueError("Duplicate item/condition within a population model configuration.")
        keys.add(key)

    human_rows = _rows(human_labels)
    human_keys = {(row["item_id"], row["condition"]) for row in human_rows}
    population_pairs = {(row["item_id"], row["condition"]) for row in population_rows}
    if len(human_keys) != len(human_rows):
        raise ValueError("Human labels contain duplicate item/condition rows.")
    if missing_keys := human_keys - population_pairs:
        raise ValueError(f"{len(missing_keys)} human rows are absent from population labels.")
    if any(row.get("human_label") not in _LABELS - {"UNPARSEABLE"} for row in human_rows):
        raise ValueError("Every human row needs a valid human_label.")

    design = json.loads(sampling_design.read_text(encoding="utf-8"))
    required = {"version", "seed", "n", "strata_columns"}
    if missing_design := required - design.keys():
        raise ValueError(f"Sampling design lacks keys: {sorted(missing_design)}")
    if design["n"] != len(human_rows):
        raise ValueError("Sampling design n does not match the human label row count.")
    strata = design["strata_columns"]
    if not isinstance(strata, list) or not strata or not all(isinstance(x, str) for x in strata):
        raise ValueError("strata_columns must be a non-empty list of strings.")
    if unknown_strata := set(strata) - header:
        raise ValueError(f"Sampling strata absent from population labels: {sorted(unknown_strata)}")
    population_sha256 = hashlib.sha256(population.read_bytes()).hexdigest()
    if design.get("population_sha256") not in (None, population_sha256):
        raise ValueError("Sampling design population hash does not match population_labels.csv.")

    assisted_rows = 0
    if ai_assisted is not None:
        assisted = _rows(ai_assisted)
        assisted_keys = set()
        for row in assisted:
            key = (row.get("item_id", ""), row.get("condition", ""))
            if key not in human_keys or key in assisted_keys:
                raise ValueError("AI-assisted rows must be unique and present in human labels.")
            assisted_keys.add(key)
        assisted_rows = len(assisted)
        if assisted_rows != expected_ai_assisted:
            raise ValueError(
                f"AI-assisted file has {assisted_rows} rows, expected {expected_ai_assisted}."
            )

    return {
        "population_rows": len(population_rows),
        "human_rows": len(human_rows),
        "population_sha256": population_sha256,
        "strata_columns": strata,
        "ai_assisted_rows": assisted_rows,
    }
