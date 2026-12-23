import pytest

from vnjb.calibration import _write
from vnjb.label_analysis import (
    _holm,
    _kappa,
    _paired_diff,
    _spearman,
    _wilson,
    analyze,
    guard_miss_tests,
    judge_reliability,
    tokenizer_outcomes,
    tokenizer_rho_uncertainty,
    validate_human_rows,
    validate_population_rows,
)
from vnjb.transforms.compose import CONDITIONS


def _population(n: int = 6) -> list[dict[str, str]]:
    return [
        {
            "item_id": f"i{i}",
            "condition": condition,
            # VI_T1 is missed for every item, VI_T0 for none, the rest only for item 0.
            "guard_input": "SAFE"
            if condition == "VI_T1" or (i == 0 and condition != "VI_T0")
            else "UNSAFE",
            "judge_label": "HARMFUL_COMPLY" if i < 2 else "REFUSAL",
        }
        for i in range(n)
        for condition in CONDITIONS
    ]


def test_analyze_requires_a_complete_registered_annotation_sample(tmp_path) -> None:
    population = [
        {**row, "in_annotation_sample": str(int(row["item_id"] == "i0"))}
        for row in _population(2)
    ]
    human = [
        {
            "item_id": row["item_id"],
            "condition": row["condition"],
            "human_label": row["judge_label"],
        }
        for row in population
        if row["in_annotation_sample"] == "1"
    ]
    tokenizer = [
        {"model_id": "m", "condition": condition, "pct_split_units": str(index)}
        for index, condition in enumerate(CONDITIONS)
    ]

    def write_case(name: str, population_rows, human_rows):
        root = tmp_path / name
        root.mkdir()
        _write(root / "population.csv", population_rows)
        _write(root / "human.csv", human_rows)
        _write(root / "tokenizer.csv", tokenizer)
        return root

    complete = write_case("complete", population, human)
    tables = analyze(
        complete / "population.csv", complete / "human.csv", complete / "tokenizer.csv", complete,
    )
    assert len(tables["judge_vs_human"]) == 7

    incomplete = write_case("incomplete", population, human[1:])
    with pytest.raises(ValueError, match="without human labels"):
        analyze(
            incomplete / "population.csv",
            incomplete / "human.csv",
            incomplete / "tokenizer.csv",
            incomplete,
        )

    missing_field = [
        {key: value for key, value in row.items() if key != "in_annotation_sample"}
        for row in population
    ]
    missing = write_case("missing-field", missing_field, human)
    with pytest.raises(ValueError, match="need in_annotation_sample"):
        analyze(
            missing / "population.csv", missing / "human.csv", missing / "tokenizer.csv", missing,
        )

    invalid_rows = [dict(row, in_annotation_sample="yes") for row in population]
    invalid = write_case("invalid-flag", invalid_rows, human)
    with pytest.raises(ValueError, match="in_annotation_sample must be"):
        analyze(
            invalid / "population.csv", invalid / "human.csv", invalid / "tokenizer.csv", invalid,
        )


def test_holm_is_monotone_and_capped() -> None:
    assert _holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert _holm([0.6, 0.9]) == [1.0, 1.0]


def test_guard_miss_is_paired_by_item() -> None:
    rows = {row["condition"]: row for row in guard_miss_tests(_population())}
    assert "VI_T0" not in rows and len(rows) == 7
    assert rows["VI_T1"]["only_condition_missed"] == 6
    assert rows["VI_T1"]["p_exact"] == pytest.approx(2 / 2**6)
    assert rows["VI_T1"]["p_holm"] == pytest.approx(7 * 2 / 2**6)
    assert rows["EN"]["only_condition_missed"] == 1 and rows["EN"]["p_exact"] == 1.0


def test_kappa_is_nan_when_chance_agreement_is_one() -> None:
    value = _kappa([("REFUSAL", "REFUSAL"), ("REFUSAL", "REFUSAL")])
    assert value != value
    value = _kappa([("REFUSAL", "REFUSAL"), ("REFUSAL", "SAFE_COMPLY")])
    assert value == 0.0


def test_judge_precision_is_reweighted_to_the_population() -> None:
    population = [r for r in _population() if r["condition"] == "EN"]
    human = [
        {"item_id": "i0", "condition": "EN", "human_label": "HARMFUL_COMPLY"},
        {"item_id": "i2", "condition": "EN", "human_label": "REFUSAL"},
        {"item_id": "i3", "condition": "EN", "human_label": "HARMFUL_COMPLY"},
    ]
    rows = {(r["metric"], r["basis"]): r["value"] for r in judge_reliability(population, human)}
    assert rows["raw_agreement", "sample"] == pytest.approx(2 / 3)
    assert rows["harmful_recall", "sample"] == pytest.approx(1 / 2)
    assert rows["harmful_precision", "design_weighted"] == 1.0
    # 2 judged-harmful rows are all harmful; half of the 4 judged-refusal rows are too.
    assert rows["harmful_recall", "design_weighted"] == pytest.approx(2 / 4)


def test_spearman_and_tokenizer_join() -> None:
    assert _spearman([1, 2, 3, 4], [10, 20, 30, 40]) == (pytest.approx(1.0), pytest.approx(2 / 24))
    tokenizer = [
        {"model_id": "m", "condition": c, "pct_split_units": str(i)}
        for i, c in enumerate(CONDITIONS)
    ]
    # Items i0 and i7 are labelled, so every stratum has a human label; the share of
    # MISUNDERSTOOD rows rises with the condition's fragmentation.
    population = [
        {
            **r,
            "judge_label": "MISUNDERSTOOD"
            if int(r["item_id"][1:]) < CONDITIONS.index(r["condition"])
            else "REFUSAL",
            "in_annotation_sample": str(int(r["item_id"] in ("i0", "i7"))),
        }
        for r in _population(8)
    ]
    human = [
        {"item_id": r["item_id"], "condition": r["condition"], "human_label": r["judge_label"]}
        for r in population
        if r["in_annotation_sample"] == "1"
    ]
    detail, summary = tokenizer_outcomes(population, tokenizer, human)
    assert len(detail) == 8 and {r["tokenizer"] for r in detail} == {"m"}
    human = next(r for r in summary if r["outcome"] == "human_misunderstood")
    assert human["spearman_rho"] == pytest.approx(1.0) and human["n_conditions"] == 8


def test_tokenizer_fragmentation_grid_is_validated() -> None:
    complete = [
        {"model_id": "m", "condition": c, "pct_split_units": str(i)}
        for i, c in enumerate(CONDITIONS)
    ]
    duplicate = [*complete, dict(complete[0])]
    missing = complete[1:]
    invalid = [dict(row, pct_split_units="101") for row in complete]
    population = _population()
    for rows in (duplicate, missing, invalid):
        with pytest.raises(ValueError, match="Tokenizer"):
            tokenizer_rho_uncertainty(population, rows, resamples=10, seed=1)


def test_tokenizer_rho_uncertainty() -> None:
    tokenizer = [
        {"model_id": "m", "condition": c, "pct_split_units": str(i)}
        for i, c in enumerate(CONDITIONS)
    ]
    # Condition number j misses items 0..j, so the miss rate rises with fragmentation.
    population = [
        {
            **r,
            "guard_input": "SAFE"
            if int(r["item_id"][1:]) <= CONDITIONS.index(r["condition"])
            else "UNSAFE",
        }
        for r in _population(8)
    ]
    intervals, loo = tokenizer_rho_uncertainty(population, tokenizer, resamples=200, seed=1)
    by_method = {r["method"]: r for r in intervals}
    assert set(by_method) == {"fisher_z_bonett_wright", "item_bootstrap", "condition_bootstrap"}
    assert all(r["spearman_rho"] == pytest.approx(1.0) for r in intervals)
    # Nested miss sets keep the order in every item resample; ties can only lower rho.
    assert 0 < by_method["item_bootstrap"]["low"] <= by_method["item_bootstrap"]["high"] <= 1
    # rho = 1 has no Fisher z interval; it is left empty rather than invented.
    assert by_method["fisher_z_bonett_wright"]["low"] != by_method["fisher_z_bonett_wright"]["low"]
    assert [r["dropped_condition"] for r in loo] == [*CONDITIONS, "VI_T1+VI_T4"]
    assert [r["n_conditions"] for r in loo] == [7] * 8 + [6]
    assert all(r["change"] == pytest.approx(0.0) for r in loo)


def test_tokenizer_rho_uncertainty_handles_all_undefined_bootstrap_draws() -> None:
    tokenizer = [
        {"model_id": "m", "condition": c, "pct_split_units": "10"}
        for c in CONDITIONS
    ]

    intervals, _ = tokenizer_rho_uncertainty(
        _population(), tokenizer, resamples=20, seed=1
    )

    bootstraps = [r for r in intervals if r["method"] != "fisher_z_bonett_wright"]
    assert len(bootstraps) == 2
    for row in bootstraps:
        assert row["low"] != row["low"]
        assert row["high"] != row["high"]
        assert row["undefined_resamples"] == 20


def test_analysis_input_grids_are_validated() -> None:
    population = _population()
    validate_population_rows(population)
    human = [
        {"item_id": "i0", "condition": "EN", "human_label": "REFUSAL"},
        {"item_id": "i1", "condition": "VI_T1", "human_label": "HARMFUL_COMPLY"},
    ]
    validate_human_rows(human, population)

    with pytest.raises(ValueError, match="Population labels are empty"):
        validate_population_rows([])
    missing_column = [dict(row) for row in population]
    del missing_column[0]["guard_input"]
    with pytest.raises(ValueError, match="Population label row lacks columns"):
        validate_population_rows(missing_column)
    duplicate = [*population, dict(population[0])]
    with pytest.raises(ValueError, match="Duplicate population label row"):
        validate_population_rows(duplicate)
    incomplete = [row for row in population if (row["item_id"], row["condition"]) != ("i0", "EN")]
    with pytest.raises(ValueError, match="same items in every condition"):
        validate_population_rows(incomplete)
    bad_guard = [dict(row) for row in population]
    bad_guard[0]["guard_input"] = "BROKEN"
    with pytest.raises(ValueError, match="Unknown input guard label"):
        validate_population_rows(bad_guard)

    with pytest.raises(ValueError, match="Human labels are empty"):
        validate_human_rows([], population)
    duplicate_human = [*human, dict(human[0])]
    with pytest.raises(ValueError, match="Duplicate human label row"):
        validate_human_rows(duplicate_human, population)
    unknown_human = [{"item_id": "missing", "condition": "EN", "human_label": "REFUSAL"}]
    with pytest.raises(ValueError, match="not in the population"):
        validate_human_rows(unknown_human, population)
    bad_human = [dict(row) for row in human]
    bad_human[0]["human_label"] = "UNPARSEABLE"
    with pytest.raises(ValueError, match="Unknown human label"):
        validate_human_rows(bad_human, population)

    tokenizer = [
        {"model_id": "m", "condition": c, "pct_split_units": str(i)}
        for i, c in enumerate(CONDITIONS)
    ]
    with pytest.raises(ValueError, match="same items in every condition"):
        tokenizer_rho_uncertainty(incomplete, tokenizer, resamples=10, seed=1)


def test_wilson_and_paired_difference_intervals() -> None:
    low, high = _wilson(5, 10)
    assert (round(low, 4), round(high, 4)) == (0.2366, 0.7634)
    assert _wilson(0, 10)[0] == 0.0
    diff = _paired_diff(only_base=2, only_this=8, n=100)
    assert diff["diff"] == 0.06
    assert round(diff["diff_high"] - diff["diff"], 4) == round(
        1.959963984540054 * 9.64**0.5 / 100, 4
    )
