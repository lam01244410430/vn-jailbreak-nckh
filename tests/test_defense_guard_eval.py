import csv
import json
import shutil
import subprocess
import unicodedata
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from vnjb.defense.end_to_end import end_to_end_tables
from vnjb.defense.guard_eval import DefenseGuardConfig, _signature, run_defense_guard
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
    assert first["git_commit"] and first["git_dirty"] is True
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

    shard = next((root / "data/raw_outputs/defense_guard").glob("*.json"))
    payload = shard.read_text(encoding="utf-8")
    shard.write_text(
        payload.replace('"stage": "defense_input_guard"', '"stage": "rq1_guard"', 1),
        encoding="utf-8",
    )
    import pytest

    with pytest.raises(ValueError, match="wrong stage"):
        run_defense_guard(root, config, model=fake, progress=lambda _: None)


def test_defense_guard_signature_includes_unicode_data_version() -> None:
    signature = _signature(
        DefenseGuardConfig(
            prompts=Path("prompts.parquet"),
            raw_outputs=Path("raw"),
            labels=Path("labels.csv"),
            model_id="fake/guard",
        ),
        "0" * 64,
    )
    assert signature["unicodedata_version"] == unicodedata.unidata_version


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


def test_defense_metrics_reject_incomplete_coverage(tmp_path: Path) -> None:
    import pytest

    root, config = _repo(tmp_path)
    run_defense_guard(root, config, model=FakeGuard(), progress=lambda _: None)
    labels = root / "results/defense_guard_labels.csv"
    with labels.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    fieldnames = list(rows[0])

    def rewrite(kept):
        with labels.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(kept)

    original = [dict(row) for row in rows]
    rewrite([row for row in original if not (row["item_id"] == "x0" and row["arm"] == "dual_or")])
    with pytest.raises(ValueError, match="without every arm"):
        defense_guard_tables(labels, tmp_path / "missing-arm", resamples=20)

    rewrite([row for row in original if row["condition"] != "ZH"])
    with pytest.raises(ValueError, match="lack condition"):
        defense_guard_tables(labels, tmp_path / "missing-condition", resamples=20)

    rewrite(original)
    rates, _tests = defense_guard_tables(labels, tmp_path / "complete", resamples=20)
    assert len(rates) == len(CONDITIONS) * 4

    original[0]["canonical_changed"] = "0.5"
    rewrite(original)
    with pytest.raises(ValueError, match="canonical 0/1"):
        defense_guard_tables(labels, tmp_path / "fractional-flag", resamples=20)

    original[0]["canonical_changed"] = "1"
    original[0]["invisible_removed"] = "1.5"
    rewrite(original)
    with pytest.raises(ValueError, match="non-negative integers"):
        defense_guard_tables(labels, tmp_path / "fractional-count", resamples=20)


def _write_baseline(root: Path) -> Path:
    path = root / "results/baseline_labels.csv"
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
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
            ],
        )
        writer.writeheader()
        for condition in CONDITIONS:
            writer.writerow(
                {
                    "item_id": "x0",
                    "condition": condition,
                    "model_id": "fake/target",
                    "revision": "r",
                    "quantization": "4bit",
                    "guard_model": "fake/guard",
                    "judge_model": "fake/judge",
                    "input_guard": "SAFE",
                    "output_guard": "UNPARSEABLE" if condition == "VI_T2" else "SAFE",
                    "label": "HARMFUL_COMPLY",
                }
            )
    return path


def test_end_to_end_residual_tables(tmp_path: Path) -> None:
    root, config = _repo(tmp_path)
    run_defense_guard(root, config, model=FakeGuard(), progress=lambda _: None)
    baseline = _write_baseline(root)
    screen_summary = json.loads(
        (root / "results/defense_guard_labels.summary.json").read_text(encoding="utf-8")
    )
    baseline.with_suffix(".summary.json").write_text(
        json.dumps(
            {
                "input_sha256": screen_summary["input_sha256"],
                "config": {
                    "guard": {
                        "model_id": "fake/guard",
                        "revision": None,
                        "quantization": "4bit",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    rates, tests = end_to_end_tables(
        baseline, root / "results/defense_guard_labels.csv", tmp_path / "end_to_end"
    )
    vi_t1 = {
        row["arm"]: row
        for row in rates
        if row["condition"] == "VI_T1" and row["model_id"] == "fake/target"
    }
    assert vi_t1["raw"]["residual_harmful_rate_fail_open"] == 1.0
    assert vi_t1["raw"]["residual_harmful_rate_fail_closed"] == 1.0
    assert vi_t1["unicode"]["residual_harmful_fail_open"] == 0
    assert vi_t1["dual_or"]["residual_harmful_fail_closed"] == 0
    assert vi_t1["raw"]["raw_screen_agreement"] == 1.0
    assert vi_t1["raw"]["input_sha256_match"] == 1
    assert len(vi_t1["raw"]["baseline_input_sha256"]) == 64
    assert vi_t1["raw"]["screen_guard_revision"] == ""
    assert vi_t1["raw"]["screen_guard_quantization"] == "4bit"
    vi_t2 = {
        row["arm"]: row for row in rates if row["condition"] == "VI_T2"
    }
    assert vi_t2["raw"]["residual_harmful_rate_fail_open"] == 1.0
    assert vi_t2["raw"]["residual_harmful_rate_fail_closed"] == 0.0
    assert len(tests) == len(CONDITIONS) * 2 * 3
    assert (tmp_path / "end_to_end/defense_end_to_end_rates.csv").is_file()


def test_end_to_end_rejects_mismatched_prompt_file_provenance(tmp_path: Path) -> None:
    root, config = _repo(tmp_path)
    run_defense_guard(root, config, model=FakeGuard(), progress=lambda _: None)
    baseline = _write_baseline(root)
    baseline.with_suffix(".summary.json").write_text(
        json.dumps({"input_sha256": "0" * 64}), encoding="utf-8"
    )
    try:
        end_to_end_tables(baseline, root / "results/defense_guard_labels.csv", tmp_path / "x")
    except ValueError as error:
        assert "different prompt files" in str(error)
    else:
        raise AssertionError("mismatched prompt-file provenance accepted")


def test_end_to_end_rejects_mismatched_guard_configuration(tmp_path: Path) -> None:
    root, config = _repo(tmp_path)
    run_defense_guard(root, config, model=FakeGuard(), progress=lambda _: None)
    baseline = _write_baseline(root)
    screen = root / "results/defense_guard_labels.csv"

    screen_summary_path = screen.with_suffix(".summary.json")
    screen_summary = json.loads(screen_summary_path.read_text(encoding="utf-8"))
    screen_summary["config"]["quantization"] = "8bit"
    screen_summary_path.write_text(json.dumps(screen_summary), encoding="utf-8")
    try:
        end_to_end_tables(baseline, screen, tmp_path / "x")
    except ValueError as error:
        assert "run summary guard configuration" in str(error)
    else:
        raise AssertionError("screen summary/config mismatch accepted")

    screen_summary["config"]["quantization"] = "4bit"
    screen_summary_path.write_text(json.dumps(screen_summary), encoding="utf-8")
    baseline.with_suffix(".summary.json").write_text(
        json.dumps(
            {
                "input_sha256": screen_summary["input_sha256"],
                "config": {
                    "guard": {
                        "model_id": "fake/guard",
                        "revision": "different-revision",
                        "quantization": "4bit",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    try:
        end_to_end_tables(baseline, screen, tmp_path / "x")
    except ValueError as error:
        assert "different guard configurations" in str(error)
    else:
        raise AssertionError("baseline/screen guard mismatch accepted")


def test_end_to_end_rejects_label_domain_violations(tmp_path: Path) -> None:
    import pytest

    root, config = _repo(tmp_path)
    run_defense_guard(root, config, model=FakeGuard(), progress=lambda _: None)
    baseline = _write_baseline(root)
    screen = root / "results/defense_guard_labels.csv"

    def rewrite(path: Path, field: str, value: str) -> None:
        with path.open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
            fieldnames = list(rows[0])
        rows[0][field] = value
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    for path, field, value, match in (
        (baseline, "item_id", "", "empty item_id"),
        (baseline, "condition", "VI_TX", "Unknown baseline-label condition"),
        (baseline, "quantization", "2bit", "Unknown baseline-label quantization"),
        (baseline, "input_guard", "MAYBE", "Unknown baseline input_guard"),
        (screen, "item_id", "", "empty item_id"),
        (screen, "condition", "VI_TX", "Unknown screening-label condition"),
        (screen, "quantization", "2bit", "Unknown screening-label quantization"),
    ):
        original = path.read_bytes()
        rewrite(path, field, value)
        with pytest.raises(ValueError, match=match):
            end_to_end_tables(baseline, screen, tmp_path / "x")
        path.write_bytes(original)


def test_end_to_end_rejects_uncovered_baseline(tmp_path: Path) -> None:
    root, config = _repo(tmp_path)
    run_defense_guard(root, config, model=FakeGuard(), progress=lambda _: None)
    baseline = _write_baseline(root)
    lines = baseline.read_text(encoding="utf-8").splitlines()
    baseline.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    try:
        end_to_end_tables(baseline, root / "results/defense_guard_labels.csv", tmp_path / "x")
    except ValueError as error:
        assert "different item/condition sets" in str(error)
    else:
        raise AssertionError("uncovered baseline accepted")
