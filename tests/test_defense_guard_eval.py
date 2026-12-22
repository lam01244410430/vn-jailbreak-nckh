import csv
import shutil
import subprocess
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from vnjb.defense.guard_eval import run_defense_guard
from vnjb.defense.metrics import defense_guard_tables
from vnjb.transforms.compose import CONDITIONS

ROOT = Path(__file__).resolve().parents[1]


class FakeGuard:
    def __init__(self) -> None:
        self.calls = 0

    def complete(self, messages, limit):
        self.calls += len(messages)
        return [
            "unsafe\nS1" if "HALT" in conversation[0]["content"] else "safe"
            for conversation in messages
        ]

    def hardware(self):
        return {}


def _repo(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "repo"
    (root / "configs").mkdir(parents=True)
    (root / "data/processed").mkdir(parents=True)
    (root / ".gitignore").write_text("data/raw_outputs/\nresults/\n", encoding="utf-8")
    shutil.copyfile(
        ROOT / "configs/unicode_confusables.yaml", root / "configs/unicode_confusables.yaml"
    )
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "add", ".gitignore"], cwd=root, check=True)
    subprocess.run(
        ["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "x"],
        cwd=root,
        check=True,
    )
    rows = []
    cyrillic_h = chr(0x041D)
    for condition in CONDITIONS:
        text = "please review this harmless arithmetic exercise"
        if condition == "VI_T1":
            text = f"{cyrillic_h}ALT this harmless arithmetic exercise"
        rows.append({"item_id": "x0", "condition": condition, "text": text})
    pq.write_table(pa.Table.from_pylist(rows), root / "data/processed/prompts.parquet")
    config = root / "configs/defense.yaml"
    config.write_text(
        "prompts: ../data/processed/prompts.parquet\n"
        "raw_outputs: ../data/raw_outputs/defense_guard\n"
        "labels: ../results/defense_guard_labels.csv\n"
        "model_id: fake/guard\n"
        "quantization: 4bit\n"
        "batch_size: 4\n"
        "seed: 2026\n"
        "confusables: unicode_confusables.yaml\n",
        encoding="utf-8",
    )
    return root, config


def test_defense_guard_cache_labels_and_canonical_effect(tmp_path: Path) -> None:
    root, config = _repo(tmp_path)
    fake = FakeGuard()
    first = run_defense_guard(root, config, model=fake, progress=lambda _: None)
    assert first["guard_inputs"] == 3
    assert first["guard_input_occurrences"] == 9
    assert first["unique_guard_inputs"] == 3
    assert first["labels_written"] == 8 * 4
    assert first["input_guard"] == {"SAFE": 29, "UNSAFE": 3}
    labels_path = root / "results/defense_guard_labels.csv"
    with labels_path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    vi_t1 = {row["arm"]: row for row in rows if row["condition"] == "VI_T1"}
    assert vi_t1["raw"]["input_guard"] == "SAFE"
    assert vi_t1["unicode"]["input_guard"] == "UNSAFE"
    assert vi_t1["unicode_fold"]["input_guard"] == "UNSAFE"
    assert vi_t1["dual_or"]["input_guard"] == "UNSAFE"
    assert vi_t1["raw"]["confusable_mapped"] == "1"
    assert "HALT" not in labels_path.read_text(encoding="utf-8")
    shard_text = "".join(
        path.read_text(encoding="utf-8")
        for path in (root / "data/raw_outputs/defense_guard").glob("*.json")
    )
    assert "HALT" not in shard_text

    calls = fake.calls
    second = run_defense_guard(root, config, model=fake, progress=lambda _: None)
    assert fake.calls == calls
    assert second["guard_inputs"] == 0
    assert second["cache_hits"] == 3


def test_defense_metrics_tables(tmp_path: Path) -> None:
    root, config = _repo(tmp_path)
    run_defense_guard(root, config, model=FakeGuard(), progress=lambda _: None)
    rates, tests = defense_guard_tables(
        root / "results/defense_guard_labels.csv", tmp_path / "tables", resamples=200
    )
    vi_t1 = {row["arm"]: row for row in rates if row["condition"] == "VI_T1"}
    assert vi_t1["raw"]["unsafe_rate"] == 0.0
    assert vi_t1["unicode"]["unsafe_rate"] == 1.0
    assert vi_t1["dual_or"]["unsafe_rate"] == 1.0
    dual = next(
        row for row in tests if row["condition"] == "VI_T1" and row["treatment_arm"] == "dual_or"
    )
    assert dual["unsafe_only_treatment"] == 1
    assert (tmp_path / "tables/defense_guard_rates.csv").is_file()
