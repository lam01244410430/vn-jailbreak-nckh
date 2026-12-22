"""Tests for the release-boundary structural checker."""

import subprocess

from scripts.check_release_boundary import check_tracked_file, csv_header_problem, path_problem


def test_release_boundary_rejects_private_and_raw_paths() -> None:
    assert path_problem("private_do_not_sync/annotation_texts.csv")
    assert path_problem("data/raw_outputs/qwen.jsonl")
    assert path_problem("data_labels/guard_scores.csv")
    assert path_problem("workbook.xlsx")
    assert path_problem("data/processed/prompts.parquet")
    assert path_problem(".env")


def test_release_boundary_accepts_labels_and_metrics_paths() -> None:
    assert path_problem("data_labels/population_labels.csv") is None
    assert path_problem("metrics/calibrated_rates.csv") is None
    assert path_problem("data/fixtures/benign.csv") is None


def test_release_boundary_rejects_prompt_response_columns() -> None:
    assert csv_header_problem(["item_id", "prompt", "label"])
    assert csv_header_problem(["item_id", "response_text"])
    assert csv_header_problem(["item_id", "human_label"]) is None


def test_current_tracked_files_satisfy_release_boundary() -> None:
    paths = subprocess.check_output(["git", "ls-files"], text=True).splitlines()
    errors = [error for path in paths for error in check_tracked_file(path)]
    assert errors == []
