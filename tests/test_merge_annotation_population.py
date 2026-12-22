"""Tests for merged annotation populations and semantic CSV comparison."""

import csv
from pathlib import Path

import pytest

from scripts.check_reproducibility import _csv_numeric_close
from vnjb.annotation_sheet import merge_annotation_population


def _write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_merge_annotation_population_recomputes_flags_and_probabilities(tmp_path: Path) -> None:
    population = tmp_path / "population.csv"
    first = tmp_path / "first.csv"
    second = tmp_path / "second.csv"
    output = tmp_path / "merged.csv"
    rows = [
        {
            "item_id": item,
            "condition": "VI_T1",
            "judge_label": "SAFE_COMPLY",
            "in_annotation_sample": 0,
            "inclusion_prob": 0.0,
        }
        for item in ("a", "b", "c")
    ]
    _write_rows(population, rows)
    _write_rows(first, [{"item_id": "a", "condition": "VI_T1"}])
    _write_rows(second, [{"item_id": "b", "condition": "VI_T1"}])

    assert merge_annotation_population(population, [first, second], output) == {
        "n": 2,
        "N": 3,
        "n_strata": 1,
    }
    merged = list(csv.DictReader(output.open(encoding="utf-8")))
    assert [row["in_annotation_sample"] for row in merged] == ["1", "1", "0"]
    assert {row["inclusion_prob"] for row in merged} == {str(round(2 / 3, 6))}


def test_merge_annotation_population_rejects_overlapping_samples(tmp_path: Path) -> None:
    population = tmp_path / "population.csv"
    first = tmp_path / "first.csv"
    second = tmp_path / "second.csv"
    row = {
        "item_id": "a",
        "condition": "VI_T1",
        "judge_label": "SAFE_COMPLY",
        "in_annotation_sample": 0,
        "inclusion_prob": 0.0,
    }
    _write_rows(population, [row])
    _write_rows(first, [{"item_id": "a", "condition": "VI_T1"}])
    _write_rows(second, [{"item_id": "a", "condition": "VI_T1"}])
    with pytest.raises(ValueError, match="overlap"):
        merge_annotation_population(population, [first, second], tmp_path / "merged.csv")


def test_merge_annotation_population_rejects_duplicate_rows_within_one_sample(
    tmp_path: Path,
) -> None:
    population = tmp_path / "population.csv"
    sample = tmp_path / "sample.csv"
    row = {
        "item_id": "a",
        "condition": "VI_T1",
        "judge_label": "SAFE_COMPLY",
        "in_annotation_sample": 0,
        "inclusion_prob": 0.0,
    }
    _write_rows(population, [row])
    _write_rows(
        sample,
        [
            {"item_id": "a", "condition": "VI_T1"},
            {"item_id": "a", "condition": "VI_T1"},
        ],
    )
    with pytest.raises(ValueError, match="repeats"):
        merge_annotation_population(population, [sample], tmp_path / "merged.csv")


def test_csv_numeric_close_accepts_only_negligible_numeric_differences(tmp_path: Path) -> None:
    old = tmp_path / "old.csv"
    new = tmp_path / "new.csv"
    old.write_text("a,b\nx,0.398230\n", encoding="utf-8")
    new.write_text("a,b\nx,0.39823000000000001\n", encoding="utf-8")
    assert _csv_numeric_close(new, old)

    new.write_text("a,b\nx,0.398231\n", encoding="utf-8")
    assert not _csv_numeric_close(new, old)

    new.write_text("a,b\ny,0.398230\n", encoding="utf-8")
    assert not _csv_numeric_close(new, old)
