import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _markdown(path: str) -> str:
    notebook = json.loads((ROOT / path).read_text(encoding="utf-8"))
    return "\n".join(
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell.get("cell_type") == "markdown"
    )


def test_guard_notebooks_do_not_call_corrected_rebuilds_exact_replicas() -> None:
    for path in ("notebooks/kaggle_guard_scores.ipynb", "notebooks/kaggle_normalise_guard.ipynb"):
        text = _markdown(path)
        assert "not the exact malformed prompt set" in text
        assert "Attach the original `prompts.parquet`" in text
        assert "replication gate still decides" in text
