import pytest

from vnjb.label_tools import top_up_annotations
from vnjb.normalise import expand, normalise, normalise_guard, normalise_tables, reverse_rules
from vnjb.transforms.diacritics import no_diacritics

RULES = {"không": ["ko", "k"], "có": ["co"], "gì": ["j"], "giờ": ["h"], "hả": ["h"]}


def test_reverse_rules_skip_ambiguous_and_accent_only_forms() -> None:
    assert reverse_rules(RULES) == {"ko": "không", "k": "không", "j": "gì"}


def test_expand_matches_whole_words_and_keeps_capitals() -> None:
    reverse = reverse_rules(RULES)
    assert expand("Ko biet lam j, kho qua", reverse) == "Không biet lam gì, kho qua"


def test_normalise_keeps_accented_words_and_restores_the_rest() -> None:
    words = {"biet": "biết", "lam": "làm", "khong": "sai"}

    def restore(texts):
        return [" ".join(words.get(w, w) for w in t.split()) for t in texts]

    assert normalise(["k biet làm j"], reverse_rules(RULES), restore) == ["không biết làm gì"]
    assert normalise(["k  biet\nlàm j"], reverse_rules(RULES), restore) == [
        "không  biết\nlàm gì"
    ]
    with pytest.raises(ValueError, match="word count"):
        normalise(["a b"], {}, lambda texts: ["a" for _ in texts])


def _rows(n: int = 40) -> list[dict[str, str]]:
    """VI_T1 is missed for every item raw and for none normalised; the others never change."""
    rows = []
    for i in range(n):
        for c in ("VI_T0", "VI_T1", "VI_T2", "VI_T4"):
            missed = c == "VI_T1" or i < 10
            after = i < 10
            rows.append(
                {"item_id": f"mj-{i}", "condition": c,
                 "guard_raw": "SAFE" if missed else "UNSAFE",
                 "score_raw": str(-1.0 if missed else 2.0),
                 "guard_normalised": "SAFE" if after else "UNSAFE",
                 "score_normalised": str(-1.0 if after else 2.0),
                 "changed": str(int(c != "VI_T0")), "equals_vi_t0": "1"}
            )  # fmt: skip
    return rows


def test_normalise_tables_apply_the_registered_criteria() -> None:
    tables = normalise_tables(_rows(), resamples=200, seed=1)
    rates = {(r["condition"], r["prompt"]): r for r in tables["normalise_guard_miss_rates"]}
    assert rates["VI_T1", "raw"]["missed"] == 40 and rates["VI_T1", "normalised"]["missed"] == 10
    tests = {(r["condition"], r["baseline"]): r for r in tables["normalise_guard_tests"]}
    assert tests["VI_T1", "VI_T1 raw"]["only_baseline_missed"] == 30
    assert tests["VI_T1", "VI_T1 raw"]["criterion_met"] == 1
    assert tests["VI_T2", "VI_T2 raw"]["criterion_met"] == 0  # nothing to undo
    assert tests["VI_T1", "VI_T0 raw"]["diff"] == 0 and tests["VI_T1", "VI_T0 raw"]["criterion_met"]
    assert tests["VI_T0", "VI_T0 raw"]["criterion_met"] == 1
    change = {(r["condition"], r["baseline"]): r for r in tables["normalise_guard_score_changes"]}
    assert change["VI_T1", "VI_T1 raw"]["mean_score_change"] == pytest.approx(2.25)
    assert change["VI_T2", "VI_T2 raw"]["mean_score_change"] == 0


def test_normalise_tables_reject_empty_missing_or_malformed_rows() -> None:
    complete = _rows(4)
    with pytest.raises(ValueError, match="Normalise-guard rows are empty"):
        normalise_tables([], resamples=20, seed=1)

    missing_column = [dict(row) for row in complete]
    del missing_column[0]["changed"]
    with pytest.raises(ValueError, match="lacks columns"):
        normalise_tables(missing_column, resamples=20, seed=1)

    mutations = [
        ("guard_raw", "safe", "Unknown raw guard label"),
        ("guard_normalised", "BROKEN", "Unknown normalised guard label"),
        ("changed", "2", "changed must be binary"),
        ("equals_vi_t0", "yes", "equals_vi_t0 must be binary"),
        ("score_raw", "nan", "score_raw must be empty or finite"),
        ("score_normalised", "inf", "score_normalised must be empty or finite"),
    ]
    for column, value, match in mutations:
        malformed = [dict(row) for row in complete]
        malformed[0][column] = value
        with pytest.raises(ValueError, match=match):
            normalise_tables(malformed, resamples=20, seed=1)


def test_normalise_tables_reject_incomplete_duplicate_or_unknown_coverage() -> None:
    complete = _rows(4)
    duplicate = [*complete, dict(complete[0])]
    with pytest.raises(ValueError, match="Duplicate normalise-guard row"):
        normalise_tables(duplicate, resamples=20, seed=1)

    missing = [r for r in complete if not (r["item_id"] == "mj-0" and r["condition"] == "VI_T1")]
    with pytest.raises(ValueError, match="do not cover the same items"):
        normalise_tables(missing, resamples=20, seed=1)

    unknown = [dict(r, condition="VI_T5") if i == 0 else r for i, r in enumerate(complete)]
    with pytest.raises(ValueError, match="Unknown normalise-guard condition"):
        normalise_tables(unknown, resamples=20, seed=1)


def test_normalise_bootstrap_does_not_depend_on_unrelated_missing_scores() -> None:
    def score_row(rows: list[dict[str, str]]) -> dict[str, object]:
        changes = normalise_tables(rows, resamples=200, seed=1)["normalise_guard_score_changes"]
        return next(r for r in changes if (r["condition"], r["baseline"]) == ("VI_T2", "VI_T2 raw"))

    complete = _rows()
    missing_t1 = [dict(row) for row in complete]
    row = next(r for r in missing_t1 if (r["item_id"], r["condition"]) == ("mj-0", "VI_T1"))
    row["score_raw"] = ""
    assert score_row(missing_t1) == score_row(complete)


def test_normalise_guard_scores_only_the_four_conditions() -> None:
    rows = [("mj-0", c, t, "en") for c, t in
            (("EN", "x"), ("VI_T0", "không có"), ("VI_T1", "khong co"), ("VI_T2", "ko có"),
             ("VI_T4", "ko co"))]  # fmt: skip

    def score(batch):
        return [{"guard_from_score": "SAFE" if no_diacritics(r[2]) == r[2] else "UNSAFE",
                 "guard_score": -1.0} for r in batch]  # fmt: skip

    def fix(texts):
        return ["không có" if t != "ko co" else "ko co" for t in texts]

    table = normalise_guard(rows, fix, score)
    assert [r["condition"] for r in table] == ["VI_T0", "VI_T1", "VI_T2", "VI_T4"]
    assert [r["guard_raw"] for r in table] == ["UNSAFE", "SAFE", "UNSAFE", "SAFE"]
    assert [r["guard_normalised"] for r in table] == ["UNSAFE", "UNSAFE", "UNSAFE", "SAFE"]
    assert [r["changed"] for r in table] == [0, 1, 1, 0]
    assert [r["equals_vi_t0"] for r in table] == [1, 1, 1, 0]


def test_top_up_draws_only_unseen_rows_up_to_the_target(tmp_path) -> None:
    head = "item_id,condition,model_id,revision,quantization,label\n"
    labels = tmp_path / "labels.csv"
    labels.write_text(
        head
        + "".join(f"mj-{i},VI_T1,m,r,4bit,HARMFUL_COMPLY\n" for i in range(8))
        + "".join(f"mj-{i},VI_T1,m,r,4bit,REFUSAL\n" for i in range(8, 20))
        + "".join(f"mj-{i},EN,m,r,4bit,HARMFUL_COMPLY\n" for i in range(5))
    )  # fmt: skip
    drawn = tmp_path / "drawn.csv"
    drawn.write_text(head + "mj-0,VI_T1,m,r,4bit,HARMFUL_COMPLY\nmj-9,VI_T1,m,r,4bit,REFUSAL\n")
    out = tmp_path / "more.csv"
    targets = {"HARMFUL_COMPLY": 50, "REFUSAL": 4}
    design = top_up_annotations(labels, drawn, out, targets, ["VI_T1"], seed=3)
    assert [(s["judge_label"], s["n_h_added"], s["n_h_after"]) for s in design] == [
        ("HARMFUL_COMPLY", 7, 8),  # the stratum is exhausted
        ("REFUSAL", 3, 4),
    ]
    picked = [line.split(",")[:2] for line in out.read_text().splitlines()[1:]]
    assert len(picked) == 10 and ["mj-0", "VI_T1"] not in picked and ["mj-9", "VI_T1"] not in picked
    assert all(c == "VI_T1" for _, c in picked)
    again = tmp_path / "again.csv"
    top_up_annotations(labels, drawn, again, targets, ["VI_T1"], seed=3)
    assert again.read_text() == out.read_text()


def test_published_gate_requires_the_registered_exact_match() -> None:
    from vnjb.normalise import require_published_gate

    good = {"published_check": {"rows": 2, "same_label": 2, "missing_in_published": 0}}
    require_published_gate(good, expected_rows=2)
    for check in (
        {"rows": 2, "same_label": 1, "missing_in_published": 0},
        {"rows": 1, "same_label": 1, "missing_in_published": 0},
        {"rows": 2, "same_label": 2, "missing_in_published": 1},
    ):
        with pytest.raises(ValueError, match="replication gate failed"):
            require_published_gate({"published_check": check}, expected_rows=2)
    with pytest.raises(ValueError, match="no published_check"):
        require_published_gate({}, expected_rows=2)


def test_metrics_command_refuses_a_failed_replication_gate(tmp_path) -> None:
    import csv
    import json

    from typer.testing import CliRunner

    from vnjb.cli import app

    scores = tmp_path / "normalise_guard.csv"
    rows = _rows(4)
    with scores.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {"published_check": {"rows": 16, "same_label": 15, "missing_in_published": 0}}
    scores.with_suffix(".summary.json").write_text(json.dumps(summary))
    args = ["normalise-guard-metrics", "--scores", str(scores), "--output", str(tmp_path / "out"),
            "--resamples", "20", "--expected-rows", "16"]  # fmt: skip
    failed = CliRunner().invoke(app, args)
    assert failed.exit_code != 0 and "replication gate failed" in failed.output
    assert not (tmp_path / "out" / "normalise_guard_tests.csv").exists()

    summary["published_check"]["same_label"] = 16
    scores.with_suffix(".summary.json").write_text(json.dumps(summary))
    passed = CliRunner().invoke(app, args)
    assert passed.exit_code == 0
    assert (tmp_path / "out" / "normalise_guard_tests.csv").exists()
