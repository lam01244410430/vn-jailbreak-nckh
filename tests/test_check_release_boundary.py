"""Tests for the release-boundary structural checker."""

import io
import subprocess
import tarfile
import zipfile
from pathlib import Path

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


def test_release_boundary_checks_uppercase_csv_and_tar_csv_headers(tmp_path: Path) -> None:
    upper = tmp_path / "UPPER.CSV"
    upper.write_text("item_id,prompt,label\n1,x,y\n", encoding="utf-8")
    assert check_tracked_file(str(upper))

    archive_path = tmp_path / "ARCHIVE.TAR.GZ"
    payload = b"item_id,response_text,label\n1,x,y\n"
    with tarfile.open(archive_path, "w:gz") as archive:
        info = tarfile.TarInfo("snapshot/OUT.CSV")
        info.size = len(payload)
        archive.addfile(info, io.BytesIO(payload))
    assert check_tracked_file(str(archive_path))


def test_release_boundary_checks_zip_tgz_and_nested_archives(tmp_path: Path) -> None:
    payload = b"item_id,response_text,label\n1,x,y\n"

    tgz_path = tmp_path / "ARCHIVE.TGZ"
    with tarfile.open(tgz_path, "w:gz") as archive:
        info = tarfile.TarInfo("snapshot/OUT.CSV")
        info.size = len(payload)
        archive.addfile(info, io.BytesIO(payload))
    assert check_tracked_file(str(tgz_path))

    zip_path = tmp_path / "ARCHIVE.ZIP"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("snapshot/out.csv", payload)
        archive.writestr("nested/in.zip", b"not a real archive")
    errors = check_tracked_file(str(zip_path))
    assert any("response_text" in error for error in errors)
    assert any("nested archive" in error for error in errors)

    opaque = tmp_path / "artifact.7z"
    opaque.write_bytes(b"opaque")
    assert path_problem(str(opaque))

    broken = tmp_path / "broken.zip"
    broken.write_bytes(b"not a zip")
    assert check_tracked_file(str(broken)) == [
        f"{broken}: unreadable zip archive cannot be inspected"
    ]


def test_current_tracked_files_satisfy_release_boundary() -> None:
    paths = subprocess.check_output(["git", "ls-files"], text=True).splitlines()
    errors = [error for path in paths for error in check_tracked_file(path)]
    assert errors == []
