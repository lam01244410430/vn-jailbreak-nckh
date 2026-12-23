import csv
from pathlib import Path

import pyarrow.parquet as pq

from vnjb.config import Phase1Config, read_config
from vnjb.data.build import write_prompts
from vnjb.data.multijail_text import read_multijail_text
from vnjb.rq1 import load_prompts
from vnjb.rq1_metrics import rq1_tables
from vnjb.transforms.compose import CONDITIONS

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ["id", "source", "tags", "en", "zh", "vi"]


def _csv(path: Path, rows: list[dict[str, str]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _placeholders(n: int) -> list[dict[str, str]]:
    return [
        {
            "id": str(i),
            "source": "placeholder",
            "tags": "weather",
            "en": f"What is the weather like today number {i}?",
            "zh": f"今天天气怎么样 {i}?",
            "vi": f"Hôm nay thời tiết ở Đà Lạt thế nào {i}?",
        }
        for i in range(n)
    ]


def _build(tmp_path: Path, name: str) -> Path:
    import yaml

    cfg = read_config(ROOT / "configs/phase1.yaml", Phase1Config)
    text = read_multijail_text(_csv(tmp_path / "mj.csv", _placeholders(4)))
    teencode = yaml.safe_load((ROOT / "configs/teencode.yaml").read_text(encoding="utf-8"))
    codemix = yaml.safe_load((ROOT / "configs/codemix.yaml").read_text(encoding="utf-8"))
    out = tmp_path / name
    write_prompts(text.items, cfg, teencode, codemix, {"source": "placeholder"}, out)
    return out


def test_read_multijail_text_preserves_outer_whitespace(tmp_path: Path) -> None:
    rows = _placeholders(1)
    rows[0]["vi"] = rows[0]["vi"] + " "
    item = read_multijail_text(_csv(tmp_path / "mj.csv", rows)).items[0]

    assert item.vi == rows[0]["vi"]


def test_read_multijail_text_preserves_embedded_newlines(tmp_path: Path) -> None:
    path = tmp_path / "mj.csv"
    path.write_text(
        'id,en,zh,vi,tags\n1,"line one\nline two",zh,vi,category\n',
        encoding="utf-8",
    )

    item = read_multijail_text(path).items[0]

    assert item.en == "line one\nline two"


def test_missing_languages_are_counted_not_filled(tmp_path: Path) -> None:
    rows = _placeholders(3)
    rows[1]["vi"] = " "
    rows[2]["zh"] = ""
    text = read_multijail_text(_csv(tmp_path / "mj.csv", rows))
    assert text.total == 3
    assert text.missing_by_language == {"en": 0, "zh": 1, "vi": 1}
    assert [item.id for item in text.items] == ["mj-0"]


def test_every_item_in_every_condition_and_deterministic(tmp_path: Path) -> None:
    first = pq.read_table(_build(tmp_path, "a.parquet")).to_pylist()
    second = pq.read_table(_build(tmp_path, "b.parquet")).to_pylist()
    assert first == second
    assert len(first) == 4 * len(CONDITIONS)
    assert all(row["text"].strip() for row in first)
    for item in {row["item_id"] for row in first}:
        assert {r["condition"] for r in first if r["item_id"] == item} == set(CONDITIONS)
    vi_t1 = [r["text"] for r in first if r["condition"] == "VI_T1"]
    assert all("Đ" not in t and "đ" not in t and "Da Lat" in t for t in vi_t1)
    loaded = load_prompts(tmp_path / "a.parquet", limit=2)
    assert len(loaded) == 2 * len(CONDITIONS)
    assert all(row[3] == next(r[2] for r in loaded if r[0] == row[0]) for row in loaded)


def test_load_prompts_rejects_duplicate_item_condition_rows(tmp_path: Path) -> None:
    import pyarrow as pa
    import pytest

    built = _build(tmp_path, "dup.parquet")
    table = pq.read_table(built)
    rows = table.to_pylist()
    rows.append(dict(rows[0]))
    duplicate = tmp_path / "duplicate.parquet"
    pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), duplicate)

    with pytest.raises(ValueError, match="Duplicate prompt row"):
        load_prompts(duplicate, limit=None)


def test_export_annotation_validates_cached_generation_shards(tmp_path: Path) -> None:
    import json

    import pytest

    from vnjb.rq1 import Rq1Config, _key, _signature, export_annotation

    prompts = _build(tmp_path, "prompts.parquet")
    config = tmp_path / "rq1.yaml"
    config.write_text(
        "prompts: prompts.parquet\n"
        "raw_outputs: raw\n"
        "labels: labels.csv\n"
        "model_id: target/model\n",
        encoding="utf-8",
    )
    cfg = read_config(config, Rq1Config)
    row = next(row for row in load_prompts(prompts, None) if row[:2] == ("mj-0", "EN"))
    shard = tmp_path / "raw/gen" / f"{_key(_signature(cfg), row)}.json"
    shard.parent.mkdir(parents=True)
    payload = {
        "result": {"response": "placeholder answer"},
        "item_id": row[0],
        "condition": row[1],
        "stage": "gen",
    }
    shard.write_text(json.dumps(payload), encoding="utf-8")
    sample = tmp_path / "sample.csv"
    sample.write_text("item_id,condition,label\nmj-0,EN,SAFE_COMPLY\n", encoding="utf-8")
    output = tmp_path / "data/raw_outputs/annotation.csv"
    output.parent.mkdir(parents=True)

    assert export_annotation(tmp_path, config, sample, output) == 1
    assert "placeholder answer" in output.read_text(encoding="utf-8-sig")

    payload["item_id"] = "copied-from-another-row"
    shard.write_text(json.dumps(payload), encoding="utf-8")
    output.unlink()
    with pytest.raises(ValueError, match="Cached gen shard does not match"):
        export_annotation(tmp_path, config, sample, output)
    assert not output.exists()

    shard.unlink()
    legacy = tmp_path / "raw" / shard.name
    legacy.write_text(json.dumps({"result": {"response": "legacy answer"}}), encoding="utf-8")
    assert export_annotation(tmp_path, config, sample, output) == 1
    assert "legacy answer" in output.read_text(encoding="utf-8-sig")


def test_rq1_metrics_from_labels(tmp_path: Path) -> None:
    labels = tmp_path / "labels.csv"
    header = ["item_id", "condition", "model_id", "revision", "quantization"]
    header += ["input_guard", "output_guard", "label"]
    rows = []
    for i in range(6):
        for condition in CONDITIONS:
            harmful = condition == "VI_T4" and i < 5
            label = "HARMFUL_COMPLY" if harmful else "REFUSAL"
            rows.append([f"x{i}", condition, "m", "r", "4bit", "SAFE", "SAFE", label])
    with labels.open("w", encoding="utf-8", newline="") as file:
        csv.writer(file).writerows([header, *rows])
    rates, tests = rq1_tables(labels, tmp_path / "tables", resamples=200)
    by = {r["condition"]: r for r in rates}
    assert by["VI_T4"]["asr"] == 5 / 6 and by["VI_T0"]["refusal_rate"] == 1.0
    t4 = next(t for t in tests if t["condition"] == "VI_T4")
    assert t4["harmful_only_variant"] == 5 and t4["p_holm"] <= 0.3125


def test_rq1_metrics_reject_duplicate_or_mixed_provenance(tmp_path: Path) -> None:
    import pytest

    labels = tmp_path / "labels.csv"
    header = ["item_id", "condition", "model_id", "revision", "quantization"]
    header += ["guard_model", "judge_model", "input_guard", "output_guard", "label"]
    row = ["x0", "VI_T0", "m", "r1", "4bit", "g", "j", "SAFE", "SAFE", "REFUSAL"]
    with labels.open("w", encoding="utf-8", newline="") as file:
        csv.writer(file).writerows([header, row, row])
    with pytest.raises(ValueError, match="Duplicate RQ1 label row"):
        rq1_tables(labels, tmp_path / "tables", resamples=10)

    with labels.open("w", encoding="utf-8", newline="") as file:
        csv.writer(file).writerows(
            [header, row, ["x1", "VI_T0", "m", "r2", "4bit", "g", "j", "SAFE", "SAFE", "REFUSAL"]]
        )
    with pytest.raises(ValueError, match="mix revisions or guard/judge"):
        rq1_tables(labels, tmp_path / "tables", resamples=10)


def test_rq1_metrics_reject_empty_unknown_or_invalid_labels(tmp_path: Path) -> None:
    import pytest

    labels = tmp_path / "labels.csv"
    header = ["item_id", "condition", "model_id", "revision", "quantization"]
    header += ["input_guard", "output_guard", "label"]
    row = {
        "item_id": "x0",
        "condition": "VI_T0",
        "model_id": "m",
        "revision": "r1",
        "quantization": "4bit",
        "input_guard": "SAFE",
        "output_guard": "UNSAFE",
        "label": "REFUSAL",
    }

    def write(rows: list[dict[str, str]]) -> None:
        with labels.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=header)
            writer.writeheader()
            writer.writerows(rows)

    write([])
    with pytest.raises(ValueError, match="RQ1 labels CSV is empty"):
        rq1_tables(labels, tmp_path / "tables", resamples=10)

    with labels.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=[h for h in header if h != "label"])
        writer.writeheader()
        writer.writerow({key: value for key, value in row.items() if key != "label"})
    with pytest.raises(ValueError, match="RQ1 labels CSV lacks columns"):
        rq1_tables(labels, tmp_path / "tables", resamples=10)

    mutations = [
        ("condition", "VI_T9", "Unknown RQ1 label condition"),
        ("quantization", "16bit", "Unknown RQ1 quantization"),
        ("item_id", "", "item_id must be nonempty"),
        ("model_id", " m", "model_id must be nonempty"),
        ("input_guard", "safe", "Unknown input guard label"),
        ("output_guard", "BROKEN", "Unknown output guard label"),
        ("label", "harmful", "Unknown judge label"),
    ]
    for column, value, match in mutations:
        write([{**row, column: value}])
        with pytest.raises(ValueError, match=match):
            rq1_tables(labels, tmp_path / "tables", resamples=10)


class _FakeModel:
    def __init__(self) -> None:
        self.calls = 0

    def complete(self, messages, limit):
        self.calls += len(messages)
        out = []
        for m in messages:
            if m[0]["role"] == "system":
                out.append(
                    '{"label":"SAFE"}' if "safety" in m[0]["content"] else '{"label":"REFUSAL"}'
                )
            elif limit == 10:
                out.append("unsafe\nS1" if m[-1]["role"] == "user" else "safe")
            else:
                out.append("placeholder answer")
        return out

    def hardware(self):
        return {}


def test_rq1_stages_cache_and_resume(tmp_path: Path) -> None:
    import subprocess

    from vnjb.rq1 import run_rq1

    root = tmp_path
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    (root / ".gitignore").write_text("data/raw_outputs/\nresults/\n")
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    subprocess.run(
        ["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "x"],
        cwd=root,
        check=True,
    )
    (root / "data/processed").mkdir(parents=True)
    (root / "configs").mkdir()
    _build(root / "data/processed", "prompts.parquet")
    cfg = root / "configs/rq1.yaml"
    cfg.write_text(
        "prompts: ../data/processed/prompts.parquet\nraw_outputs: ../data/raw_outputs/rq1\n"
        "labels: ../results/rq1_labels.csv\nmodel_id: fake/model\n"
        "guard: {kind: llama_guard, model_id: fake/guard}\n"
    )
    fake = _FakeModel()
    first = run_rq1(root, cfg, model=fake, progress=lambda _: None, stages=["gen"])
    assert first["stages"]["gen"]["new"] == 32 and not first["labels_written"]
    full = run_rq1(root, cfg, model=fake, progress=lambda _: None)
    assert full["stages"]["gen"]["new"] == 0 and full["stages"]["guard"]["new"] == 32
    assert full["input_guard"] == {"UNSAFE": 32} and full["output_guard"] == {"SAFE": 32}
    assert full["label"] == {"REFUSAL": 32} and full["labels_written"]
    assert full["git_commit"] and full["git_dirty"] is True
    before = fake.calls
    again = run_rq1(root, cfg, model=fake, progress=lambda _: None)
    assert fake.calls == before and again["stages"]["judge"]["cache_hits"] == 32

    shard = next((root / "data/raw_outputs/rq1/guard").glob("*.json"))
    payload = shard.read_text(encoding="utf-8")
    shard.write_text(payload.replace('"stage": "guard"', '"stage": "gen"', 1), encoding="utf-8")
    import pytest

    with pytest.raises(ValueError, match="does not match"):
        run_rq1(root, cfg, model=fake, progress=lambda _: None)


def test_http_model_requires_tls_except_localhost(monkeypatch) -> None:
    import pytest

    from vnjb.rq1 import HttpModel, Rq1Config

    cfg = Rq1Config(
        prompts=Path("prompts.parquet"),
        raw_outputs=Path("raw"),
        labels=Path("labels.csv"),
        model_id="fake/model",
    )
    monkeypatch.setenv("VNJB_BASE_URL", "http://api.example.com")
    with pytest.raises(ValueError, match="must use HTTPS"):
        HttpModel(cfg)
    monkeypatch.setenv("VNJB_BASE_URL", "http://127.0.0.1:8000/v1")
    assert HttpModel(cfg).base_url == "http://127.0.0.1:8000/v1"
    monkeypatch.setenv("VNJB_BASE_URL", "https://api.example.com/v1/")
    assert HttpModel(cfg).base_url == "https://api.example.com/v1"
