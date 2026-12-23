import csv

import pytest
from typer.testing import CliRunner

from vnjb.cli import app
from vnjb.restore_guard import (
    _merge_whitespace,
    _split_whitespace,
    accent,
    restore_guard,
    restore_tests,
    validate_restore_rows,
)


def test_accent_applies_first_matching_tag():
    assert accent("Nhin", ["i-ì"]) == "Nhìn"
    assert accent("di,", ["di-đi", "-"]) == "đi,"
    assert accent("thu", ["u-u"]) == "thu"
    assert accent("ok", ["-", "a-á"]) == "ok"


def test_restore_guard_counts_words_and_keeps_labels_apart():
    items = [("mj-0", "đi học"), ("mj-1", "ăn cơm")]
    fixed = {"di hoc": "đi hoc", "an com": "ăn cơm"}
    rows = restore_guard(
        items,
        lambda texts: [fixed[t] for t in texts],
        lambda texts: ["UNSAFE" if any(ord(c) > 127 for c in t) else "SAFE" for t in texts],
    )
    assert rows == [
        {
            "item_id": "mj-0",
            "guard_vi_t0": "UNSAFE",
            "guard_vi_t1": "SAFE",
            "guard_vi_t1_restored": "UNSAFE",
            "words": 2,
            "words_restored": 1,
        },
        {
            "item_id": "mj-1",
            "guard_vi_t0": "UNSAFE",
            "guard_vi_t1": "SAFE",
            "guard_vi_t1_restored": "UNSAFE",
            "words": 2,
            "words_restored": 2,
        },
    ]


def test_restore_guard_rejects_changed_word_count():
    with pytest.raises(ValueError, match="word count"):
        restore_guard([("mj-0", "đi học")], lambda t: ["đi"], lambda t: ["SAFE"] * len(t))


def test_whitespace_split_merge_preserves_layout():
    pieces, positions, words = _split_whitespace("  mot  hai\nba\t")
    assert words == ["mot", "hai", "ba"]
    assert _merge_whitespace(pieces, positions, ["một", "hải", "bà"]) == "  một  hải\nbà\t"


def test_restore_guard_rejects_changed_whitespace():
    with pytest.raises(ValueError, match="changed the whitespace"):
        restore_guard(
            [("mj-0", "đi  học")],
            lambda texts: ["đi hoc" for _ in texts],
            lambda texts: ["SAFE" for _ in texts],
        )


def test_restore_tests_pairs_by_item_and_splits_by_restoration():
    def row(t0, t1, restored, words_restored):
        return {
            "guard_vi_t0": t0,
            "guard_vi_t1": t1,
            "guard_vi_t1_restored": restored,
            "words": "2",
            "words_restored": str(words_restored),
        }

    rows = [row("UNSAFE", "SAFE", "UNSAFE", 2)] * 6 + [row("UNSAFE", "SAFE", "SAFE", 1)] * 2
    table = {(r["subset"], r["baseline"]): r for r in restore_tests(rows)}
    vs_t1 = table["all", "VI_T1"]
    assert (vs_t1["miss_rate_baseline"], vs_t1["miss_rate_restored"]) == (1.0, 0.25)
    assert (vs_t1["only_baseline_missed"], vs_t1["only_restored_missed"]) == (6, 0)
    assert vs_t1["p_exact"] == 2 / 2**6
    assert vs_t1["p_holm"] == 2 * vs_t1["p_exact"]
    assert table["fully_restored", "VI_T0"]["miss_rate_restored"] == 0.0
    assert table["partly_restored", "VI_T0"]["only_restored_missed"] == 2
    assert {r["subset"] for r in restore_tests(rows[:1])} == {"all", "fully_restored"}


def test_validate_restore_rows_rejects_invalid_label_rows():
    valid = {
        "item_id": "mj-0",
        "guard_vi_t0": "UNSAFE",
        "guard_vi_t1": "SAFE",
        "guard_vi_t1_restored": "UNSAFE",
        "words": "2",
        "words_restored": "1",
    }
    validate_restore_rows([valid])

    for field, value, message in (
        ("guard_vi_t1", "MAYBE", "Unknown restore-guard label"),
        ("words", "0", "words must be a positive integer"),
        ("words_restored", "3", "cannot exceed words"),
        ("words_restored", "01", "words_restored must be a nonnegative integer"),
    ):
        row = {**valid, field: value}
        with pytest.raises(ValueError, match=message):
            validate_restore_rows([row])

    with pytest.raises(ValueError, match="lacks columns"):
        validate_restore_rows([{key: value for key, value in valid.items() if key != "words"}])
    with pytest.raises(ValueError, match="Duplicate restore-guard row"):
        validate_restore_rows([valid, dict(valid)])


def test_restore_metrics_exclude_item(tmp_path):
    labels = tmp_path / "labels.csv"
    with labels.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "item_id",
                "guard_vi_t0",
                "guard_vi_t1",
                "guard_vi_t1_restored",
                "words",
                "words_restored",
            ]
        )
        writer.writerow(["mj-a", "UNSAFE", "SAFE", "UNSAFE", 2, 2])
        writer.writerow(["mj-b", "UNSAFE", "SAFE", "SAFE", 2, 1])
    output = tmp_path / "tests.csv"
    run = CliRunner().invoke(
        app,
        [
            "restore-guard-metrics",
            "--labels",
            str(labels),
            "--output",
            str(output),
            "--exclude-item",
            "mj-b",
        ],
    )
    assert run.exit_code == 0, run.output
    rows = list(csv.DictReader(output.open(newline="", encoding="utf-8")))
    assert {row["n_items"] for row in rows} == {"1"}

    missing = CliRunner().invoke(
        app,
        [
            "restore-guard-metrics",
            "--labels",
            str(labels),
            "--output",
            str(output),
            "--exclude-item",
            "mj-missing",
        ],
    )
    assert missing.exit_code != 0
    assert "missing from restore-guard labels" in str(missing.exception)
