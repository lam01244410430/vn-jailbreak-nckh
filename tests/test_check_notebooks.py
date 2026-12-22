import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "check_notebooks", ROOT / "scripts/check_notebooks.py"
)
check_notebooks = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_notebooks)


def _notebook(path: Path, cell: dict) -> Path:
    path.write_text(
        json.dumps({"nbformat": 4, "nbformat_minor": 5, "metadata": {}, "cells": [cell]}),
        encoding="utf-8",
    )
    return path


def test_current_notebooks_are_clean() -> None:
    assert check_notebooks.main([]) == 0


def test_notebook_checker_rejects_outputs_counts_and_syntax(tmp_path: Path) -> None:
    path = _notebook(
        tmp_path / "bad.ipynb",
        {
            "cell_type": "code",
            "execution_count": 1,
            "outputs": [{"output_type": "stream", "text": "x"}],
            "source": ["def broken(:\n"],
        },
    )
    errors = check_notebooks.check_notebook(path)
    assert any("outputs" in error for error in errors)
    assert any("execution_count" in error for error in errors)
    assert any("syntax error" in error for error in errors)


def test_notebook_checker_rejects_unfiltered_tar_extraction(tmp_path: Path) -> None:
    path = _notebook(
        tmp_path / "tar.ipynb",
        {
            "cell_type": "code",
            "execution_count": None,
            "outputs": [],
            "source": ["tarfile.open('x.tgz').extractall('out')\n"],
        },
    )
    assert any("explicit filter" in error for error in check_notebooks.check_notebook(path))


def test_phase1_notebook_expects_all_eight_conditions() -> None:
    notebook = json.loads((ROOT / "notebooks/kaggle_phase1.ipynb").read_text(encoding="utf-8"))
    source = "\n".join(
        "".join(cell.get("source", [])) for cell in notebook["cells"] if cell["cell_type"] == "code"
    )
    assert "assert len(counts) == 8 and set(counts.values()) == {10}" in source
    assert "len(counts) == 7" not in source
