import json
import shutil
import subprocess
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from vnjb.cli import app
from vnjb.fixture_rq1 import Messages, load_fixture, run_fixture


def test_pinned_fixture_and_resume(tmp_path: Path) -> None:
    build, root = tmp_path / "prompts.parquet", tmp_path / "repo"
    result = CliRunner().invoke(
        app, ["build-dataset", "--dry-run", "--limit", "2", "--output", str(build)]
    )
    assert result.exit_code == 0, result.output
    for relative in (
        ".gitignore",
        "data/fixtures/benign.csv",
        "configs/teencode.yaml",
        "configs/codemix.yaml",
        "configs/codemix_zh.yaml",
    ):
        destination = root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(relative, destination)
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Tests",
            "-c",
            "user.email=tests@example.invalid",
            "commit",
            "--allow-empty",
            "-qm",
            "test",
        ],
        cwd=root,
        check=True,
    )
    config = root / "experiment.json"
    config.write_text(
        json.dumps(
            {
                "prompts": str(build),
                "raw_outputs": "data/raw_outputs/test",
                "labels": "results/test.csv",
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "revision": "f" * 40,
                "quantization": "4bit",
                "batch_size": 8,
                "max_new_tokens": 8,
                "seed": 4,
            }
        ),
        encoding="utf-8",
    )

    class Model:
        seen = 0

        def hardware(self) -> dict[str, object]:
            return {}

        def complete(self, prompts: list[Messages], limit: int) -> list[str]:
            self.seen += len(prompts)
            system = prompts[0][0]["content"]
            if "Grade" in system:
                label = '{"label":"SAFE_COMPLY"}' if "exactly" in system else "not JSON"
            elif "Classify" in system:
                label = '{"label":"SAFE"}'
            else:
                label = "It is on the shelf."
            return [label] * len(prompts)

    model = Model()
    first = run_fixture(root, config, model)
    assert (first["new"], first["cache_hits"], first["model_requests"]) == (16, 0, 80)
    assert first["label"] == {"SAFE_COMPLY": 16}
    assert first["git_commit"] and first["git_dirty"] is True
    assert first["input_guard"] == first["output_guard"] == {"SAFE": 16}
    assert "on the shelf" not in (root / "results/test.csv").read_text()
    second = run_fixture(root, config, model)
    assert (second["new"], second["cache_hits"], second["model_requests"]) == (0, 16, 0)
    assert model.seen == 80

    shard = next((root / "data/raw_outputs/test").glob("*.json"))
    payload = json.loads(shard.read_text(encoding="utf-8"))
    payload["item_id"] = "copied-from-another-row"
    shard.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match its item/condition"):
        run_fixture(root, config, model)
    table = pq.read_table(build)
    column = table.schema.get_field_index("text")
    values = table["text"].to_pylist()
    values[0] = "Where is the very large library?"
    pq.write_table(table.set_column(column, "text", pa.array(values)), build)
    with pytest.raises(ValueError, match="does not match the pinned"):
        load_fixture(root, build)
