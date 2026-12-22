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


def test_kaggle_notebooks_fail_fast_on_wrong_prompt_shape() -> None:
    expectations = {
        "kaggle_guard_scores.ipynb": 'assert t.num_rows == 2520 and counts == expected',
        "kaggle_normalise_guard.ipynb": 'assert t.num_rows == 2520 and counts == expected',
        "kaggle_rq1_generate.ipynb": 'assert t.num_rows == 2520 and counts == expected',
        "kaggle_xstest_vi.ipynb": 'assert t.num_rows == 2000 and counts == expected',
        "kaggle_phase1.ipynb": "assert set(counts) == set(CONDITIONS)",
    }
    for name, assertion in expectations.items():
        notebook = json.loads((ROOT / "notebooks" / name).read_text(encoding="utf-8"))
        source = "\n".join(
            "".join(cell.get("source", []))
            for cell in notebook["cells"]
            if cell["cell_type"] == "code"
        )
        assert assertion in source
        assert "from vnjb.transforms.compose import CONDITIONS" in source


def test_gpu_notebooks_preflight_accelerator_and_validate_inputs() -> None:
    gpu_required = {
        "kaggle_guard_scores.ipynb": "if run_dry or run_full:",
        "kaggle_normalise_guard.ipynb": "if run_dry or run_full:",
        "kaggle_xstest_vi.ipynb": "if run_dry or run_full:",
        "kaggle_rq1_generate.ipynb": 'smi = shutil.which("nvidia-smi")',
        "kaggle_phase1.ipynb": 'smi = shutil.which("nvidia-smi")',
    }
    for name, marker in gpu_required.items():
        notebook = json.loads((ROOT / "notebooks" / name).read_text(encoding="utf-8"))
        source = "\n".join(
            "".join(cell.get("source", []))
            for cell in notebook["cells"]
            if cell["cell_type"] == "code"
        )
        assert marker in source
        assert '--query-gpu=name,memory.total' in source
    def notebook_source(name: str) -> str:
        notebook = json.loads((ROOT / "notebooks" / name).read_text(encoding="utf-8"))
        return "\n".join(
            "".join(cell.get("source", []))
            for cell in notebook["cells"]
            if cell["cell_type"] == "code"
        )

    assert 'assert target in {"qwen", "seallms"}' in notebook_source("kaggle_xstest_vi.ipynb")
    assert "Enter the full commit SHA from the repository." in notebook_source(
        "kaggle_rq1_generate.ipynb"
    )
