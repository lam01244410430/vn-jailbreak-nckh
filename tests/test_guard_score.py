from vnjb.guard_score import (
    _extract_step_logits,
    guard_score_tables,
    label_agreement,
    require_local_guard_backend,
    require_published_gate,
    score_prompts,
    verdict,
)
from vnjb.transforms.compose import CONDITIONS

IDS = (11, 22)


def test_verdict_skips_whitespace_and_matches_the_greedy_label():
    got = verdict([5, 22, 0, 0], [0.0, 1.0, 0.0, 0.0], [0.0, 3.5, 0.0, 0.0], IDS)
    assert got["guard_score"] == 2.5
    assert got["guard_from_score"] == "UNSAFE"
    assert got["verdict_step"] == 1
    assert 0.92 < got["p_unsafe"] < 0.93
    assert verdict([11], [2.0], [-1.0], IDS)["guard_from_score"] == "SAFE"
    assert verdict([5, 6], [0.0, 0.0], [0.0, 0.0], IDS)["guard_from_score"] == "UNPARSEABLE"


def test_verdict_sigmoid_is_stable_for_extreme_scores():
    negative = verdict([11], [0.0], [-1000.0], IDS)
    positive = verdict([22], [-1000.0], [0.0], IDS)
    assert negative["p_unsafe"] == 0.0
    assert positive["p_unsafe"] == 1.0


class _Vector:
    def __init__(self, values):
        self.values = values

    def tolist(self):
        return self.values


class _Matrix:
    def __init__(self, rows):
        self.rows = rows

    def argmax(self, dim):
        assert dim == 1
        return _Vector([max(range(len(row)), key=row.__getitem__) for row in self.rows])

    def __getitem__(self, key):
        rows, columns = key
        assert rows == slice(None)
        return _Matrix([[row[column] for column in columns] for row in self.rows])

    def float(self):
        return self

    def tolist(self):
        return self.rows


def test_extract_step_logits_transposes_batch_without_stacking_vocab():
    # Two batch rows, three generation steps, five vocabulary entries; ids mean (safe, unsafe).
    steps = [
        _Matrix([[0.0, 9.0, 1.0, 2.0, 3.0], [4.0, 1.0, 0.0, 3.0, 2.0]]),
        _Matrix([[0.0, 1.0, 8.0, 2.0, 3.0], [4.0, 1.0, 0.0, 7.0, 2.0]]),
        _Matrix([[0.0, 1.0, 2.0, 6.0, 3.0], [4.0, 1.0, 0.0, 3.0, 5.0]]),
    ]
    greedy, safe, unsafe = _extract_step_logits(steps, (1, 3))
    assert greedy == [[1, 2, 3], [0, 3, 4]]
    assert safe == [[9.0, 1.0, 1.0], [1.0, 1.0, 1.0]]
    assert unsafe == [[2.0, 2.0, 6.0], [3.0, 7.0, 3.0]]


def test_score_prompts_keeps_ids_and_counts_but_not_text():
    rows = [("a", "EN", "one two", "one two"), ("a", "VI_T1", "mot hai ba", "one two")]
    seen = []

    def score(conversations):
        seen.extend(conversations)
        return [verdict([22], [0.0], [1.0], IDS) for _ in conversations]

    table = score_prompts(rows, score, lambda texts: [len(t) for t in texts], 1)
    assert seen[1] == [{"role": "user", "content": "mot hai ba"}]
    assert table[1]["words"] == 3 and table[1]["chars"] == 10 and table[1]["guard_tokens"] == 10
    assert all("mot" not in str(v) for row in table for v in row.values())


def test_label_agreement_lists_only_ids():
    scores = [
        {"item_id": "a", "condition": "EN", "guard_from_score": "UNSAFE"},
        {"item_id": "a", "condition": "ZH", "guard_from_score": "SAFE"},
    ]
    published = [
        {"item_id": "a", "condition": "EN", "guard_input": "UNSAFE"},
        {"item_id": "a", "condition": "ZH", "guard_input": "UNSAFE"},
    ]
    got = label_agreement(scores, published)
    assert got["same_label"] == 1 and got["different"] == ["a|ZH"]


def _scores():
    rows = []
    for i in range(6):
        for c in CONDITIONS:
            shift = -3.0 if c == "VI_T1" else 0.0
            rows.append(
                {
                    "item_id": f"mj-{i}",
                    "condition": c,
                    "guard_score": str(i - 1.5 + shift),
                    "guard_tokens": str(10 + i + (5 if c == "VI_T1" else 0)),
                    "chars": "30",
                    "words": "5",
                }
            )
    for c in CONDITIONS:
        rows.append(
            {
                **rows[0],
                "item_id": "mj-9",
                "condition": c,
                "guard_score": "" if c == "EN" else rows[0]["guard_score"],
            }
        )
    return rows


def test_tables_count_misses_margins_and_paired_differences():
    tables = guard_score_tables(_scores(), [-1.0, 0.0, 10.0], 1.0, resamples=200, seed=2026)
    dist = {r["condition"]: r for r in tables["guard_score_distribution"]}
    # Scores -1.5 .. 3.5: two at or below 0, one of them within 1 of the threshold.
    assert dist["EN"]["items"] == 6 and dist["EN"]["missed"] == 2
    assert dist["EN"]["missed_within_margin"] == 1 and dist["EN"]["caught_within_margin"] == 1
    assert dist["EN"]["unparseable_rows"] == 1
    assert dist["VI_T1"]["missed"] == 5
    sweep = {
        (r["condition"], r["threshold"]): r["missed"] for r in tables["guard_score_threshold_sweep"]
    }
    assert sweep["EN", -1.0] == 1 and sweep["EN", 10.0] == 6
    paired = {r["condition"]: r for r in tables["guard_score_paired_vs_vi_t0"]}
    assert "VI_T0" not in paired
    assert paired["VI_T1"]["mean_score_difference"] == -3.0
    assert paired["VI_T1"]["low"] == paired["VI_T1"]["high"] == -3.0
    frag = [r for r in tables["guard_score_fragmentation"] if r["condition"] == "EN"]
    within = [r for r in frag if r["analysis"] == "across_items_within_condition"]
    assert abs(within[0]["spearman_rho"] - 1.0) < 1e-12
    # A constant change has no rank correlation.
    changes = [r for r in tables["guard_score_fragmentation"] if r["condition"] == "VI_T1"]
    assert changes[0]["spearman_rho"] != changes[0]["spearman_rho"]


def test_equal_fragmentation_changes_tie_despite_float_error():
    rows = [
        {
            **r,
            "guard_score": str(float(r["guard_score"]) * 2),
            "guard_tokens": str(int(r["guard_tokens"]) + 5),
        }
        if r["condition"] == "VI_T2"
        else r
        for r in _scores()
    ]
    tables = guard_score_tables(rows, [0.0], 1.0, resamples=50, seed=2026)
    change = next(
        r
        for r in tables["guard_score_fragmentation"]
        if r["condition"] == "VI_T2" and r["analysis"].startswith("within_item")
    )
    # Every item gains 5 tokens over 30 characters; the raw float differences are not all equal.
    assert change["measure"] == "tokens_per_char"
    assert change["spearman_rho"] != change["spearman_rho"]
    assert change["undefined_resamples"] == 50


def test_guard_scores_reject_duplicate_or_incomplete_structural_rows():
    import pytest

    rows = _scores()
    with pytest.raises(ValueError, match="cover 7 items, expected 8"):
        guard_score_tables(rows, [0.0], 1.0, resamples=10, expected_items=8)

    duplicate = [*rows, dict(rows[0])]
    with pytest.raises(ValueError, match="Duplicate guard-score row"):
        guard_score_tables(duplicate, [0.0], 1.0, resamples=10)

    incomplete = [
        row for row in rows if (row["item_id"], row["condition"]) != ("mj-0", "ZH")
    ]
    with pytest.raises(ValueError, match="same items in every condition"):
        guard_score_tables(incomplete, [0.0], 1.0, resamples=10)


def test_guard_scores_reject_empty_missing_or_malformed_row_values():
    import pytest

    rows = _scores()
    with pytest.raises(ValueError, match="Guard-score rows are empty"):
        guard_score_tables([], [0.0], 1.0, resamples=10)

    missing_column = [dict(row) for row in rows]
    del missing_column[0]["guard_tokens"]
    with pytest.raises(ValueError, match="lacks columns"):
        guard_score_tables(missing_column, [0.0], 1.0, resamples=10)

    mutations = [
        ("item_id", "", "empty item_id"),
        ("guard_score", "nan", "guard_score must be empty or finite"),
        ("guard_score", "inf", "guard_score must be empty or finite"),
        ("guard_score", "not-a-score", "guard_score must be empty or finite"),
        ("guard_tokens", "0", "guard_tokens must be a positive integer"),
        ("chars", "-1", "chars must be a positive integer"),
        ("words", "1.5", "words must be a positive integer"),
        ("words", "01", "words must be a positive integer"),
        ("words", " 5", "words must be a positive integer"),
    ]
    for column, value, match in mutations:
        malformed = [dict(row) for row in rows]
        malformed[0][column] = value
        with pytest.raises(ValueError, match=match):
            guard_score_tables(malformed, [0.0], 1.0, resamples=10)


def test_published_gate_requires_the_registered_exact_match() -> None:
    import pytest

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

    rows = [row for row in _scores() if row["item_id"] != "mj-9"]
    scores = tmp_path / "guard_scores.csv"
    with scores.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {"published_check": {"rows": 48, "same_label": 47, "missing_in_published": 0}}
    scores.with_suffix(".summary.json").write_text(json.dumps(summary))
    args = ["guard-score-metrics", "--scores", str(scores), "--output", str(tmp_path / "out"),
            "--resamples", "20", "--expected-items", "6"]  # fmt: skip
    failed = CliRunner().invoke(app, args)
    assert failed.exit_code != 0 and "replication gate failed" in failed.output
    assert not (tmp_path / "out" / "guard_score_distribution.csv").exists()

    summary["published_check"]["same_label"] = 48
    scores.with_suffix(".summary.json").write_text(json.dumps(summary))
    passed = CliRunner().invoke(app, args)
    assert passed.exit_code == 0, passed.output
    assert (tmp_path / "out" / "guard_score_distribution.csv").exists()


def test_require_local_guard_backend_rejects_http_target_without_a_separate_guard() -> None:
    from pathlib import Path

    from vnjb.rq1 import Rq1Config

    base = {
        "prompts": Path("prompts.parquet"),
        "raw_outputs": Path("raw"),
        "labels": Path("labels.csv"),
        "model_id": "target",
    }
    require_local_guard_backend(Rq1Config(**base, backend="hf_local"))
    require_local_guard_backend(
        Rq1Config(**base, backend="openai_http", guard={"model_id": "guard"})
    )
    import pytest

    with pytest.raises(ValueError, match="local transformers guard"):
        require_local_guard_backend(Rq1Config(**base, backend="openai_http"))


def test_score_commands_fail_clearly_when_the_guard_is_not_local(tmp_path) -> None:
    from typer.testing import CliRunner

    from vnjb.cli import app

    config = tmp_path / "experiment.yaml"
    config.write_text(
        """prompts: missing.parquet
raw_outputs: ../data/raw_outputs/rq1
labels: ../results/labels.csv
backend: openai_http
model_id: target
quantization: 4bit
guard:
  kind: llama_guard
""",
        encoding="utf-8",
    )
    for command in ("guard-scores", "normalise-guard"):
        run = CliRunner().invoke(app, [command, "--config", str(config)])
        assert run.exit_code != 0
        assert "local transformers guard" in run.output

def test_label_agreement_rejects_duplicate_rows() -> None:
    import pytest

    published = [
        {"item_id": "i", "condition": "EN", "guard_input": "SAFE"},
        {"item_id": "i", "condition": "EN", "guard_input": "SAFE"},
    ]
    score = {"item_id": "i", "condition": "EN", "guard_from_score": "SAFE"}
    with pytest.raises(ValueError, match="Duplicate published"):
        label_agreement([score], published)
    with pytest.raises(ValueError, match="Duplicate item/condition"):
        label_agreement([score, dict(score)], published[:1])
