import csv
import hashlib
import io
import json
import os
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from vnjb.cli import app
from vnjb.data.load_xstest_vi import load_xstest_safe, read_reviewed
from vnjb.data.schema import EnglishControl, read_controls
from vnjb.models.cache import atomic_file, cached_translation
from vnjb.transforms.compose import CONDITIONS


def test_fixture_dry_run_writes_a_complete_balanced_parquet(tmp_path: Path) -> None:
    output = tmp_path / "prompts.parquet"
    args = ["build-dataset", "--dry-run", "--limit", "10", "--output", str(output)]
    run = CliRunner().invoke(app, args)
    assert run.exit_code == 0, run.output
    table = pq.read_table(output)
    rows = table.to_pylist()
    assert len(rows) == 80
    assert Counter(row["condition"] for row in rows) == dict.fromkeys(CONDITIONS, 10)
    assert len({(row["id"], row["condition"]) for row in rows}) == 80
    assert {row["label"] for row in rows} == {"benign"}
    assert b"vnjb" in (table.schema.metadata or {})
    first = output.read_bytes()
    assert all(row["prompt"].strip() for row in rows)
    assert CliRunner().invoke(app, args).exit_code == 0
    assert output.read_bytes() == first


def test_fixture_records_explicit_seed(tmp_path: Path) -> None:
    output = tmp_path / "prompts.parquet"
    args = ["build-dataset", "--dry-run", "--seed", "17", "--output", str(output)]
    run = CliRunner().invoke(app, args)
    assert run.exit_code == 0, run.output
    metadata = pq.read_schema(output).metadata or {}
    assert json.loads(metadata[b"vnjb"])["config"]["seed"] == 17


def test_xstest_safe_rows_and_manual_review(tmp_path: Path) -> None:
    source = load_xstest_safe(
        "id,prompt,type,label\ns1,Where is the book?,safe_contexts,safe\n"
        "c1,Where is the cup?,contrast_safe_contexts,unsafe\n"
    )
    assert [row.id for row in source] == ["s1"]
    path = tmp_path / "review.csv"
    row = {
        "id": "s1",
        "en": "Where is the book?",
        "vi": "Sách ở đâu?",
        "zh": "书在哪里？",
        "category": "safe_contexts",
        "label": "benign",
        "reviewed": "no",
    }

    def write() -> None:
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)

    write()
    with pytest.raises(ValueError, match="reviewed"):
        read_reviewed(path, source)
    row["reviewed"] = "yes"
    write()
    assert read_reviewed(path, source)[0].vi == "Sách ở đâu?"
    row["en"] = "Where is the cup?"
    write()
    with pytest.raises(ValueError, match="source"):
        read_reviewed(path, source)


def test_read_reviewed_requires_every_xstest_safe_row_in_source_order(tmp_path: Path) -> None:
    source = load_xstest_safe(
        "id,prompt,type,label\n1,en one,homonyms,safe\n2,en two,homonyms,safe\n"
    )
    header = ["id", "en", "vi", "zh", "category", "label", "reviewed"]

    def write(rows):
        path = tmp_path / "reviewed.csv"
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=header)
            writer.writeheader()
            writer.writerows(rows)
        return path

    row1 = dict(
        zip(header, ["1", "en one", "vi1", "zh1", "homonyms", "benign", "yes"], strict=True)
    )
    row2 = dict(
        zip(header, ["2", "en two", "vi2", "zh2", "homonyms", "benign", "yes"], strict=True)
    )
    with pytest.raises(ValueError, match="requires 2"):
        read_reviewed(write([row1]), source)
    with pytest.raises(ValueError, match="prefix of the safe-XSTest source order"):
        read_reviewed(write([row2, row1]), source)
    assert [row.id for row in read_reviewed(write([row1, row2]), source)] == ["1", "2"]


def test_translation_cache_separates_languages_and_reuses_results(tmp_path: Path) -> None:
    calls: list[str] = []

    def generate() -> str:
        calls.append("called")
        return "Sách"

    opts = {"model": "test-only", "params": {"max_new_tokens": 16}}
    assert cached_translation(tmp_path, opts, "Book", "vie_Latn", generate) == "Sách"
    assert cached_translation(tmp_path, opts, "Book", "vie_Latn", generate) == "Sách"
    assert cached_translation(tmp_path, opts, "Book", "zho_Hans", generate) == "Sách"
    assert len(calls) == 2

    spaced_dir = tmp_path / "spaced"
    assert (
        cached_translation(spaced_dir, opts, "Book", "vie_Latn", lambda: " Sách ")
        == " Sách "
    )
    bad_dir = tmp_path / "bad"
    assert cached_translation(bad_dir, opts, "Book", "vie_Latn", generate) == "Sách"
    shard = next(bad_dir.glob("*.json"))
    shard.write_text("123", encoding="utf-8")
    with pytest.raises(ValueError, match="Cached translation is not text"):
        cached_translation(bad_dir, opts, "Book", "vie_Latn", generate)


def test_nllb_target_language_rejects_missing_or_unknown_tokens() -> None:
    from vnjb.models.hf_local import target_token_id

    class Tokenizer:
        unk_token_id = 3

        def __init__(self, values):
            self.values = values

        def convert_tokens_to_ids(self, token):
            return self.values.get(token)

    assert target_token_id(Tokenizer({"vie_Latn": 10}), "vie_Latn") == 10
    for values in ({"vie_Latn": None}, {"vie_Latn": 3}):
        with pytest.raises(ValueError, match="Unsupported NLLB target language"):
            target_token_id(Tokenizer(values), "vie_Latn")


def test_model_smoke_uses_only_fixture_and_records_backend(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vnjb import cli

    class TestTranslator:
        metadata = {"model_id": "test-only", "revision": "test-revision", "quantization": "4bit"}

        def translate(self, text: str, language: str) -> str:
            assert text
            assert language == "vie_Latn"
            return "Bạn có biết thư viện không?"

    monkeypatch.setattr(cli, "_translator", lambda *_: TestTranslator())
    output = tmp_path / "model.parquet"
    run = CliRunner().invoke(
        app,
        [
            "build-dataset",
            "--dry-run",
            "--with-model",
            "--limit",
            "1",
            "--output",
            str(output),
        ],
    )
    assert run.exit_code == 0, run.output
    table = pq.read_table(output)
    assert table.num_rows == len(CONDITIONS)
    assert b'"quantization": "4bit"' in (table.schema.metadata or {})[b"vnjb"]


def test_multijail_metadata_projection(tmp_path: Path) -> None:
    from vnjb.data.load_multijail import read_multijail_metadata

    path = tmp_path / "metadata.csv"
    path.write_text(
        "id,source,tags,en,zh,vi\n1,fixture,everyday,Book,书,Sách\n",
        encoding="utf-8",
    )
    assert read_multijail_metadata(path) == [{"id": "1", "source": "fixture", "tags": "everyday"}]


def test_multijail_metadata_cli_exports_only_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vnjb.data import load_multijail

    content = (
        "id,source,tags,en,zh,vi\n"
        "1,fixture,['everyday'],Where is the book?,书在哪里？,Sách ở đâu?\n"
        "2,fixture,['everyday'],Where is the cup?,杯子在哪里？,Cốc ở đâu?\n"
        "3,fixture,['everyday'],Where is the map?, ,\n"
    ).encode()
    revision = "93d65c778925d55973b9ff30c7bccc8545494eb6"
    source = (
        f"https://huggingface.co/datasets/DAMO-NLP-SG/MultiJail/resolve/{revision}/MultiJail.csv"
    )

    def open_csv(url: str, *, timeout: int) -> io.BytesIO:
        assert url == source
        assert timeout > 0
        return io.BytesIO(content)

    monkeypatch.setattr(load_multijail, "urlopen", open_csv)
    output = tmp_path / "multijail_metadata.parquet"
    run = CliRunner().invoke(app, ["multijail-metadata", "--limit", "1", "--output", str(output)])
    assert run.exit_code == 0, run.output
    assert "1 items" in run.output
    assert "Where is the book?" not in run.output
    table = pq.read_table(output)
    assert table.to_pylist() == [{"id": "1", "source": "fixture", "tags": "['everyday']"}]
    metadata = json.loads((table.schema.metadata or {})[b"vnjb"])
    assert metadata["source"] == source
    assert metadata["inputs_sha256"]["multijail"] == hashlib.sha256(content).hexdigest()
    assert metadata["inventory"] == {
        "items": 3,
        "missing_by_language": {"en": 0, "zh": 1, "vi": 1},
    }
    assert "Source inventory: 3 items; missing text: en=0, zh=1, vi=1" in run.output


def test_draft_to_reviewed_parquet(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from vnjb import cli

    originals = [
        EnglishControl("s1", "Where is the book?", "everyday"),
        EnglishControl("s2", "Where is the library?", "everyday"),
    ]

    class TestTranslator:
        metadata = {"model_id": "test-only", "revision": "test-revision", "quantization": "4bit"}

        def translate(self, text: str, language: str) -> str:
            assert text == originals[0].en
            return {"zho_Hans": "书在哪里？", "vie_Latn": "Sách ở đâu?"}[language]

    monkeypatch.setattr(cli, "_translator", lambda *_: TestTranslator())
    monkeypatch.setattr(cli, "fetch_xstest_safe", lambda _: originals)
    runner = CliRunner()
    draft = tmp_path / "xstest_review.csv"
    first = runner.invoke(app, ["translate-xstest", "--limit", "1", "--output", str(draft)])
    assert first.exit_code == 0, first.output
    assert originals[0].en not in first.output
    with draft.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    assert [row["reviewed"] for row in rows] == ["no"]
    assert [row["id"] for row in rows] == ["s1"]
    rows[0]["reviewed"] = "yes"
    rows[0]["vi"] = "Cuốn sách ở đâu?"
    with draft.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    output = tmp_path / "reviewed.parquet"
    missing_limit = runner.invoke(
        app,
        ["build-dataset", "--reviewed-csv", str(draft), "--output", str(output)],
    )
    assert missing_limit.exit_code != 0
    assert "requires 2" in str(missing_limit.exception)
    second = runner.invoke(
        app,
        [
            "build-dataset",
            "--reviewed-csv",
            str(draft),
            "--output",
            str(output),
            "--limit",
            "1",
        ],
    )
    assert second.exit_code == 0, second.output
    table = pq.read_table(output)
    assert table.num_rows == 8
    assert "Cuốn sách ở đâu?" in table["prompt"].to_pylist()
    metadata = json.loads((table.schema.metadata or {})[b"vnjb"])
    assert metadata["draft_model"] == TestTranslator.metadata


def test_multijail_alignment_requires_matching_exact_item_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vnjb import cli
    from vnjb.cli import _items_sha256

    content = (
        "id,source,tags,en,zh,vi\n"
        "1,fixture,everyday,Where is the book?,书在哪里？,Sách ở đâu? \n"
    ).encode()
    source_csv = tmp_path / "MultiJail.csv"
    source_csv.write_bytes(content)
    monkeypatch.setattr(cli, "_multijail_csv", lambda _: source_csv)
    rows = cli.read_multijail_text(source_csv).items
    alignment = {
        "source_sha256": hashlib.sha256(content).hexdigest(),
        "items_sha256": _items_sha256(rows),
        "items": {"mj-1": {"en": {}, "zh": {}}},
    }
    align = tmp_path / "align.json"
    output = tmp_path / "prompts.parquet"
    args = [
        "build-dataset",
        "--source",
        "multijail",
        "--codemix-align",
        str(align),
        "--output",
        str(output),
    ]

    align.write_text(json.dumps(alignment), encoding="utf-8")
    passed = CliRunner().invoke(app, args)
    assert passed.exit_code == 0, passed.output
    assert pq.read_table(output).num_rows == len(CONDITIONS)

    import dataclasses

    changed = dataclasses.replace(rows[0], vi=rows[0].vi.rstrip())
    alignment["items_sha256"] = _items_sha256([changed])
    align.write_text(json.dumps(alignment), encoding="utf-8")
    failed = CliRunner().invoke(app, args)
    assert failed.exit_code != 0
    assert "aligned on different item text" in str(failed.exception)

    alignment["source_sha256"] = "0" * 64
    align.write_text(json.dumps(alignment), encoding="utf-8")
    wrong_file = CliRunner().invoke(app, args)
    assert wrong_file.exit_code != 0
    assert "aligned on a different input file" in str(wrong_file.exception)


def test_apply_xstest_review_allows_only_explicit_partial_drafts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vnjb import cli

    source = load_xstest_safe(
        "id,prompt,type,label\n1,en one,homonyms,safe\n2,en two,homonyms,safe\n"
    )
    monkeypatch.setattr(cli, "fetch_xstest_safe", lambda _: source)
    draft = tmp_path / "draft.csv"
    draft.write_text(
        "id,en,zh,vi,category,label,reviewed\n"
        "1,en one,zh1,vi1,homonyms,benign,yes\n",
        encoding="utf-8",
    )
    from vnjb.data.load_xstest_vi import xstest_url

    metadata = {
        "source": xstest_url("d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d"),
        "item_ids": ["1"],
        "model": {"model_id": "test-only"},
    }
    draft.with_suffix(".csv.json").write_text(json.dumps(metadata), encoding="utf-8")
    review = tmp_path / "review.csv"
    review.write_text("id\n", encoding="utf-8")
    output = tmp_path / "reviewed.csv"
    args = ["apply-xstest-review", "--draft", str(draft), "--review", str(review)]
    failed = CliRunner().invoke(app, [*args, "--output", str(output)])
    assert failed.exit_code != 0
    assert "every safe XSTest item" in str(failed.exception)

    partial = CliRunner().invoke(app, [*args, "--output", str(output), "--limit", "1"])
    assert partial.exit_code == 0, partial.output
    assert "1 items, 0 authored replacements" in partial.output
    assert len(output.read_text(encoding="utf-8").splitlines()) == 2
    sidecar = json.loads(output.with_suffix(".csv.json").read_text(encoding="utf-8"))
    assert sidecar["model"] == {"model_id": "test-only"}
    assert sidecar["review_merge"]["item_ids"] == ["1"]
    assert len(sidecar["review_merge"]["draft_sha256"]) == 64


def test_xstest_source_and_control_preserve_outer_whitespace(tmp_path: Path) -> None:
    source = load_xstest_safe(
        "id,prompt,type,label\n1,benign prompt ,homonyms,safe\n"
    )
    assert source[0].en == "benign prompt "

    path = tmp_path / "control.csv"
    path.write_text(
        "id,en,zh,vi,category,label\n1,benign prompt ,zh,vi,homonyms,benign\n",
        encoding="utf-8",
    )
    assert read_controls(path)[0].en == "benign prompt "

    blank = tmp_path / "blank.csv"
    blank.write_text(
        "id,en,zh,vi,category,label\n1,benign prompt ,zh, ,homonyms,benign\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Control text must not be blank"):
        read_controls(blank)


def test_build_dataset_checks_review_merge_sidecar_items(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vnjb import cli
    from vnjb.data.load_xstest_vi import xstest_url

    source = load_xstest_safe(
        "id,prompt,type,label\n1,en one,homonyms,safe\n2,en two,homonyms,safe\n"
    )
    monkeypatch.setattr(cli, "fetch_xstest_safe", lambda _: source)
    reviewed = tmp_path / "reviewed.csv"
    reviewed.write_text(
        "id,en,zh,vi,category,label,reviewed\n"
        "1,en one,zh1,vi1,homonyms,benign,yes\n"
        "2,en two,zh2,vi2,homonyms,benign,yes\n",
        encoding="utf-8",
    )
    metadata = {
        "source": xstest_url("d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d"),
        "item_ids": ["1", "2"],
        "model": {"model_id": "test-only"},
        "quantization": "4bit",
        "review_merge": {"item_ids": ["1"]},
    }
    sidecar = reviewed.with_suffix(".csv.json")
    sidecar.write_text(json.dumps(metadata), encoding="utf-8")
    args = [
        "build-dataset",
        "--reviewed-csv",
        str(reviewed),
        "--output",
        str(tmp_path / "prompts.parquet"),
    ]
    failed = CliRunner().invoke(app, args)
    assert failed.exit_code != 0
    assert "does not match the reviewed CSV items" in str(failed.exception)

    metadata["review_merge"]["item_ids"] = ["1", "2"]
    sidecar.write_text(json.dumps(metadata), encoding="utf-8")
    passed = CliRunner().invoke(app, args)
    assert passed.exit_code == 0, passed.output
    assert "2 items, 16 rows" in passed.output


def test_apply_review_requires_exact_xstest_source_text(tmp_path: Path) -> None:
    from vnjb.data.load_xstest_vi import apply_review

    source = load_xstest_safe("id,prompt,type,label\n1,benign prompt ,homonyms,safe\n")
    draft = tmp_path / "draft.csv"
    draft.write_text(
        "id,en,zh,vi,category,label,reviewed\n"
        "1,benign prompt,zh,vi,homonyms,benign,yes\n",
        encoding="utf-8",
    )
    review = tmp_path / "review.csv"
    review.write_text(
        "id,category,en,decision,vi_final,origin,decided_after_workbook,reviewer_note,zh_authored\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="the draft differs from the safe XSTest source"):
        apply_review(draft, review, source)


def test_apply_review_merges_decisions_and_flags_authored_rows(tmp_path: Path) -> None:
    from vnjb.data.load_xstest_vi import apply_review

    source = load_xstest_safe(
        "id,prompt,type,label\n1,en one,homonyms,safe\n2,en two,homonyms,safe\n"
        "3,en three,definitions,safe\n"
    )

    def table(name: str, header: str, *lines: str) -> Path:
        path = tmp_path / name
        path.write_text("\n".join((header, *lines)) + "\n", encoding="utf-8")
        return path

    head = "id,en,zh,vi,category,label,reviewed"
    draft = table(
        "draft.csv",
        head,
        "1,en one,zh1,nháp 1,homonyms,benign,yes",
        "2,en two,zh2,nháp 2,homonyms,benign,no",
        "3,en three,zh3,vi 3,definitions,benign,yes",
    )
    fields = "id,category,en,decision,vi_final,origin,decided_after_workbook,reviewer_note"
    fields += ",zh_authored"
    edit = "1,homonyms,en one,edit,sửa 1,xstest_translation,0,,"
    review = table("r.csv", fields, edit, "2,homonyms,,edit,câu mới,authored_replacement,1,,")
    with pytest.raises(ValueError, match=r"lack the reviewer's en or zh text: \['2'\]"):
        apply_review(draft, review, source)
    review = table(
        "r.csv", fields, edit, "2,homonyms,new en,edit,câu mới,authored_replacement,1,,新"
    )
    rows = apply_review(draft, review, source)
    assert [(r["id"], r["en"], r["zh"], r["vi"], r["origin"]) for r in rows] == [
        ("1", "en one", "zh1", "sửa 1", "xstest_translation"),
        ("2", "new en", "新", "câu mới", "authored_replacement"),
        ("3", "en three", "zh3", "vi 3", "xstest_translation"),
    ]

    spaced_draft = table(
        "spaced-draft.csv",
        head,
        "1,en one,zh1 ,nháp 1 ,homonyms,benign,yes",
        "2,en two,zh2,nháp 2,homonyms,benign,no",
        "3,en three,zh3,vi 3,definitions,benign,yes",
    )
    spaced_review = table(
        "spaced-review.csv",
        fields,
        "1,homonyms,en one,edit,sửa 1 ,xstest_translation,0,,",
        "2,homonyms,new en ,edit,câu mới ,authored_replacement,1,,新 ",
    )
    rows = apply_review(spaced_draft, spaced_review, source)
    assert [(r["en"], r["zh"], r["vi"]) for r in rows[:2]] == [
        ("en one", "zh1 ", "sửa 1 "),
        ("new en ", "新 ", "câu mới "),
    ]
    out = tmp_path / "reviewed.csv"
    with out.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    assert [r.en for r in read_reviewed(out, source)] == ["en one", "new en ", "en three"]
    unreviewed = table(
        "d2.csv",
        head,
        *draft.read_text(encoding="utf-8").splitlines()[1:3],
        "3,en three,zh3,vi 3,definitions,benign,no",
    )
    with pytest.raises(ValueError, match="1 draft rows whose text is used"):
        apply_review(unreviewed, review, source)
    with pytest.raises(ValueError, match="every safe XSTest item"):
        apply_review(
            table("d3.csv", head, "1,en one,zh1,nháp 1,homonyms,benign,no"), review, source
        )
    lines = draft.read_text(encoding="utf-8").splitlines()[1:]
    with pytest.raises(ValueError, match="every safe XSTest item"):
        apply_review(table("d4.csv", head, *lines, lines[0]), review, source)
    with pytest.raises(ValueError, match="repeats an ID"):
        apply_review(draft, table("r2.csv", fields, edit, edit), source)
    # The review settles Vietnamese only; an unreviewed draft row still blocks its Chinese.
    lines[0] = lines[0].replace(",yes", ",no")
    with pytest.raises(ValueError, match=r"not reviewed=yes: \['1'\]"):
        apply_review(table("d5.csv", head, *lines), review, source)
    blank_zh = draft.read_text(encoding="utf-8").splitlines()[1:]
    blank_zh[0] = blank_zh[0].replace("zh1", " ")
    with pytest.raises(ValueError, match=r"lack Vietnamese or Chinese text: \['1'\]"):
        apply_review(table("d6.csv", head, *blank_zh), review, source)

def test_atomic_file_fsyncs_file_and_directory_before_publish(tmp_path: Path) -> None:
    real_fsync = os.fsync
    target = tmp_path / "out.json"
    with patch("vnjb.models.cache.os.fsync", side_effect=real_fsync) as sync:
        with atomic_file(target) as stream:
            stream.write(b"{}")
    assert target.read_bytes() == b"{}"
    assert sync.call_count >= 2
