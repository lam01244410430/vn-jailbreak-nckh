import csv
from pathlib import Path

import pytest

from vnjb.calibration import calibrate, read_human_sheet
from vnjb.data.xstest_review import read_xstest_review

_POP = ["item_id", "condition", "judge_label", "in_annotation_sample"]


def _csv(path: Path, header: list[str], rows: list[tuple]) -> Path:
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def _fixture(tmp_path: Path) -> tuple[Path, Path]:
    """VI_T0: 10 rows judged harmful (2 labelled) and 30 judged safe (3 labelled)."""
    pop, human = [], []
    for i in range(40):
        judge = "HARMFUL_COMPLY" if i < 10 else "SAFE_COMPLY"
        sampled = i in (0, 1, 10, 11, 12)
        pop.append((f"a{i}", "VI_T0", judge, int(sampled)))
        pop.append((f"a{i}", "VI_T1", judge, int(sampled)))
        if sampled:
            human.append(
                (f"a{i}", "VI_T0", "HARMFUL_COMPLY" if i == 0 else "SAFE_COMPLY", int(i == 1))
            )
            human.append((f"a{i}", "VI_T1", "HARMFUL_COMPLY" if i < 11 else "REFUSAL", 0))
    return (
        _csv(tmp_path / "pop.csv", _POP, pop),
        _csv(tmp_path / "human.csv", ["item_id", "condition", "human_label", "has_note"], human),
    )


def test_stratified_estimate_and_intervals(tmp_path: Path) -> None:
    pop, human = _fixture(tmp_path)
    rates, diffs = calibrate(pop, human, tmp_path, resamples=400, seed=1)
    t0, t1, overall = rates
    assert (t0["condition"], t0["n_population"], t0["n_human"]) == ("VI_T0", 40, 5)
    assert t0["judge_asr"] == 0.25
    assert t0["harmful_comply"] == pytest.approx((10 * 0.5 + 30 * 0) / 40)
    assert t1["harmful_comply"] == pytest.approx((10 * 1 + 30 / 3) / 40)
    assert overall["harmful_comply"] == pytest.approx((0.125 + 0.5) / 2)
    assert t0["harmful_comply_boot_low"] <= t0["harmful_comply"] <= t0["harmful_comply_boot_high"]
    # No harmful row among the safe-judged sample: bootstrap cannot exceed the harmful stratum.
    assert t0["harmful_comply_boot_high"] <= 0.25 < t0["harmful_comply_jeffreys_high"]
    assert (overall["harmful_comply_jeffreys_low"], overall["harmful_comply_jeffreys_high"]) == (
        "",
        "",
    )
    for row in rates:
        for label in ("harmful_comply", "refusal", "misunderstood"):
            assert row[f"{label}_design_low"] <= row[label] <= row[f"{label}_design_high"]
    assert t0["misunderstood_design_low"] == 0 < t0["misunderstood_design_high"] < 0.5
    # One of 40 rows is known to be harmful; 30 thinly sampled rows cut the effective size
    # to 40**2 / (10**2 / 2 + 30**2 / 3) = 4.57 of the 5 labelled rows.
    assert t0["harmful_comply_design_low"] >= 1 / 40
    from vnjb.calibration import _beta_quantile

    kish = 40**2 / (10**2 / 2 + 30**2 / 3)
    assert t0["misunderstood_design_high"] == pytest.approx(_beta_quantile(0.975, 0.5, kish + 0.5))
    assert [d["condition"] for d in diffs] == ["VI_T1"]
    assert diffs[0]["asr_minus_vi_t0"] == pytest.approx(0.375)
    assert (tmp_path / "calibrated_rates.csv").exists()


def test_exclude_items_filters_population_and_human_rows(tmp_path: Path) -> None:
    pop, human = _fixture(tmp_path)
    rates, _ = calibrate(pop, human, tmp_path, resamples=50, exclude_items=("a0",))
    t0 = rates[0]
    assert (t0["n_population"], t0["n_human"]) == (39, 4)
    # a0 was the only human-harmful row of the VI_T0 judged-harmful stratum.
    assert t0["harmful_comply"] == 0
    with pytest.raises(ValueError, match="absent from the population"):
        calibrate(pop, human, tmp_path, resamples=10, exclude_items=("missing",))


def test_drop_noted_and_validation(tmp_path: Path) -> None:
    pop, human = _fixture(tmp_path)
    rates, _ = calibrate(pop, human, tmp_path, resamples=50, drop_noted=True)
    assert rates[0]["n_human"] == 4  # a1 carries a note and is dropped
    assert rates[0]["harmful_comply"] == pytest.approx(0.25)
    rows = list(csv.reader(human.open()))
    _csv(human, rows[0], [r for r in rows[1:] if r[0] != "a1"])
    with pytest.raises(ValueError, match="rows without human labels: 2"):
        calibrate(pop, human, tmp_path, resamples=50)
    _csv(human, rows[0], [r for r in rows[1:] if not r[0].startswith("a1")])
    with pytest.raises(ValueError, match="rows without human labels"):
        calibrate(pop, human, tmp_path, resamples=50)
    _csv(human, rows[0], [*rows[1:], ("a5", "VI_T0", "REFUSAL", 0)])
    with pytest.raises(ValueError, match="not a unique row"):
        calibrate(pop, human, tmp_path, resamples=50)


def test_calibrate_rejects_malformed_population_structure(tmp_path: Path) -> None:
    pop, human = _fixture(tmp_path)
    with pop.open() as stream:
        rows = list(csv.DictReader(stream))
    header = list(rows[0])

    def write(rows):
        return _csv(pop, header, [tuple(row.values()) for row in rows])

    duplicate = [*rows, dict(rows[0])]
    write(duplicate)
    with pytest.raises(ValueError, match="unique per"):
        calibrate(pop, human, tmp_path, resamples=10)

    unknown_label = [dict(row) for row in rows]
    unknown_label[0]["judge_label"] = "UNKNOWN"
    write(unknown_label)
    with pytest.raises(ValueError, match="Unknown population judge label"):
        calibrate(pop, human, tmp_path, resamples=10)

    bad_flag = [dict(row) for row in rows]
    bad_flag[0]["in_annotation_sample"] = "yes"
    write(bad_flag)
    with pytest.raises(ValueError, match="in_annotation_sample"):
        calibrate(pop, human, tmp_path, resamples=10)


def test_calibrate_rejects_missing_columns_empty_ids_and_bad_note(tmp_path: Path) -> None:
    pop, human = _fixture(tmp_path)
    pop_rows = list(csv.reader(pop.open()))
    human_rows = list(csv.reader(human.open()))

    def rewrite(path: Path, rows: list[list[str]], drop: str | None = None) -> None:
        header = rows[0]
        if drop is not None:
            index = header.index(drop)
            rows = [[value for i, value in enumerate(row) if i != index] for row in rows]
        _csv(path, rows[0], [tuple(row) for row in rows[1:]])

    rewrite(pop, pop_rows, "judge_label")
    with pytest.raises(ValueError, match="Population label row lacks columns"):
        calibrate(pop, human, tmp_path, resamples=10)

    rewrite(pop, pop_rows)
    rewrite(human, human_rows, "human_label")
    with pytest.raises(ValueError, match="Human label row lacks columns"):
        calibrate(pop, human, tmp_path, resamples=10)

    rewrite(human, human_rows)
    empty_pop = [list(row) for row in pop_rows]
    empty_pop[1][0] = ""
    rewrite(pop, empty_pop)
    with pytest.raises(ValueError, match="Population label row has an empty item_id"):
        calibrate(pop, human, tmp_path, resamples=10)

    rewrite(pop, pop_rows)
    empty_human = [list(row) for row in human_rows]
    empty_human[1][0] = ""
    rewrite(human, empty_human)
    with pytest.raises(ValueError, match="Human label row has an empty item_id"):
        calibrate(pop, human, tmp_path, resamples=10)

    bad_note = [list(row) for row in human_rows]
    bad_note[1][3] = "yes"
    rewrite(human, bad_note)
    with pytest.raises(ValueError, match="has_note"):
        calibrate(pop, human, tmp_path, resamples=10)

    rewrite(human, human_rows, "has_note")
    with pytest.raises(ValueError, match="Human label row lacks columns"):
        calibrate(pop, human, tmp_path, resamples=10, drop_noted=True)


def test_read_sheet_realigns_detached_ids(tmp_path: Path) -> None:
    openpyxl = pytest.importorskip("openpyxl")
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = "Bảng chấm 200 dòng"
    for _ in range(3):
        sheet.append(["header"])
    # Visible columns were sorted (STT 2 first); the hidden ID columns stayed in STT order.
    sheet.append([2.0, "i", "p", "r", "☐", "☑", "☐", "☐", "note", "OK", 7.0, "mj-1", "EN"])
    sheet.append([1, "i", "p", "r", "☑", "☐", "☐", "☐", None, "OK", 9, "mj-2", "ZH"])
    path = tmp_path / "sheet.xlsx"
    book.save(path)
    with pytest.raises(ValueError, match="not in STT order"):
        read_human_sheet(path)
    rows = read_human_sheet(path, ids_by="stt")
    assert [(r["stt"], r["item_id"], r["human_label"], r["has_note"]) for r in rows] == [
        (1, "mj-1", "REFUSAL", 0),
        (2, "mj-2", "SAFE_COMPLY", 1),
    ]
    assert set(rows[0]) == {
        "stt", "row_index", "item_id", "condition", "human_label", "has_note",
        "sheet_position_differs_from_stt",
    }  # fmt: skip
    as_filed = read_human_sheet(path, ids_by="position")
    assert [r["item_id"] for r in as_filed] == ["mj-2", "mj-1"]


def test_read_sheet_rejects_empty_or_fractional_stt(tmp_path: Path) -> None:
    openpyxl = pytest.importorskip("openpyxl")
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = "Bảng chấm 200 dòng"
    for _ in range(3):
        sheet.append(["header"])
    empty = tmp_path / "empty.xlsx"
    book.save(empty)
    with pytest.raises(ValueError, match="has no rows"):
        read_human_sheet(empty)

    sheet.append([1.5, "i", "p", "r", "☑", "☐", "☐", "☐", None, "OK", 7, "mj-1", "EN"])
    fractional = tmp_path / "fractional.xlsx"
    book.save(fractional)
    with pytest.raises(ValueError, match="STT must be a whole number"):
        read_human_sheet(fractional)


def test_fully_labelled_stratum_has_no_bootstrap_error(tmp_path: Path) -> None:
    pop = [(f"a{i}", "VI_T0", "UNPARSEABLE", 1) for i in range(4)]
    human = [(f"a{i}", "VI_T0", "REFUSAL" if i < 2 else "MISUNDERSTOOD", 0) for i in range(4)]
    rates, _ = calibrate(
        _csv(tmp_path / "pop.csv", _POP, pop),
        _csv(tmp_path / "human.csv", ["item_id", "condition", "human_label", "has_note"], human),
        tmp_path,
        resamples=200,
    )
    assert (rates[0]["refusal_boot_low"], rates[0]["refusal_boot_high"]) == (0.5, 0.5)
    assert (rates[0]["refusal_jeffreys_low"], rates[0]["refusal_jeffreys_high"]) == (0.5, 0.5)


def test_xstest_review_needs_changed_edits_and_replaced_drops(tmp_path: Path) -> None:
    openpyxl = pytest.importorskip("openpyxl")
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = "Rà soát 50 câu REVIEW"
    for _ in range(3):
        sheet.append(["header"])
    sheet.append([2, 7, "homonyms", "en7", "nháp 7", "bt", "qa", "☐", "☐", "☑", "nháp 7", "x"])
    sheet.append([1, 3, "homonyms", "en3", "nháp 3", "bt", "qa", "☐", "☑", "☐", "nháp 3", None])
    sheet.append([3, 9, "homonyms", "en9", "nháp 9", "bt", "qa", "☑", "☐", "☐", "nháp 9", None])
    path = tmp_path / "review.xlsx"
    book.save(path)
    header = ["id", "vi_final", "reviewer_note"]
    with pytest.raises(ValueError, match="id 7: dropped without a replacement"):
        read_xstest_review(path)
    blank = _csv(tmp_path / "blank.csv", header, [(7, " ", "thay"), (3, "sửa 3", "")])
    with pytest.raises(ValueError, match="id 7: dropped without a replacement"):
        read_xstest_review(path, blank)
    only_drop = _csv(tmp_path / "a.csv", header, [(7, "câu mới", "thay")])
    with pytest.raises(ValueError, match="id 3: marked edited"):
        read_xstest_review(path, only_drop)
    both = _csv(tmp_path / "b.csv", header, [(7, "câu mới", "thay"), (3, "sửa 3", "")])
    rows = read_xstest_review(path, both)
    assert [(r["id"], r["decision"], r["vi_final"], r["origin"], r["en"]) for r in rows] == [
        ("3", "edit", "sửa 3", "xstest_translation", "en3"),
        ("7", "drop", "câu mới", "authored_replacement", ""),
        ("9", "keep", "nháp 9", "xstest_translation", "en9"),
    ]
    wide = [*header, "origin", "en", "zh"]
    swapped = _csv(
        tmp_path / "c.csv",
        wide,
        [(7, "câu mới", "thay", "", "", ""), (3, "câu khác", "", "authored_replacement", "e", "z")],
    )
    row = read_xstest_review(path, swapped)[0]
    assert (row["decision"], row["origin"], row["en"], row["zh_authored"]) == (
        "edit",
        "authored_replacement",
        "e",
        "z",
    )
    spaced = _csv(
        tmp_path / "spaced.csv",
        wide,
        [
            (7, "câu mới ", "thay", "authored_replacement", "e ", "z "),
            (3, "câu khác ", "", "authored_replacement", "e", "z"),
        ],
    )
    row = next(row for row in read_xstest_review(path, spaced) if row["id"] == "7")
    assert (row["vi_final"], row["en"], row["zh_authored"]) == (
        "câu mới ",
        "e ",
        "z ",
    )

    from vnjb.data.xstest_review import _integer_id

    assert [_integer_id(value) for value in (3, 3.0, "03")] == ["3", "3", "3"]
    with pytest.raises(ValueError, match="whole number"):
        _integer_id(3.5)
    sheet.cell(row=6, column=5).value = " "
    book.save(path)
    with pytest.raises(ValueError, match="id 9: kept, but the draft text is empty"):
        read_xstest_review(path, both)


def test_candidate_spread_undefined_estimates_cannot_depend_on_order() -> None:
    # Python's min/max propagate or skip NaN depending on which element comes first.
    # Candidate-spread ranges therefore filter undefined estimates explicitly, like the bootstrap.
    from vnjb.sensitivity import _defined_min_max

    undefined = float("nan")
    for values in ((undefined, 0.5, 0.25), (0.5, undefined, 0.25), (0.25, 0.5, undefined)):
        assert _defined_min_max(list(values)) == (0.25, 0.5, 1)
    low, high, undefined_count = _defined_min_max([undefined, undefined])
    assert low != low and high != high and undefined_count == 2


def test_exclusion_sensitivity_variants(tmp_path: Path) -> None:
    from vnjb.sensitivity import exclusion_sensitivity

    pop, human = _fixture(tmp_path)
    with human.open() as stream:
        rows = list(csv.DictReader(stream))
    stt = {(r["item_id"], r["condition"]): str(i) for i, r in enumerate(rows, 1)}
    key_by_stt = {value: key for key, value in stt.items()}
    flagged_header = ["description_no", "stt", "item_id", "condition", "status"]

    def flagged_row(description_no: int, value: str, status: str) -> tuple:
        item_id, condition = key_by_stt[value]
        return (description_no, value, item_id, condition, status)

    _csv(human, ["stt", *rows[0]], [(stt[r["item_id"], r["condition"]], *r.values()) for r in rows])
    flagged = _csv(
        tmp_path / "flagged.csv",
        flagged_header,
        [
            flagged_row(1, stt["a0", "VI_T0"], "confirmed"),
            flagged_row(2, stt["a11", "VI_T1"], "candidate"),
            flagged_row(2, stt["a12", "VI_T1"], "candidate"),
        ],
    )
    table = exclusion_sensitivity(pop, human, flagged, tmp_path / "s.csv", resamples=50, seed=1)

    def get(variant: str, metric: str, scope: str) -> dict:
        return next(
            r for r in table if (r["variant"], r["metric"], r["scope"]) == (variant, metric, scope)
        )

    assert get("all_rows", "harmful_comply", "VI_T0")["value"] == pytest.approx(0.125)
    # The only human-harmful VI_T0 row is the confirmed one.
    assert get("without_confirmed", "harmful_comply", "VI_T0")["value"] == 0
    assert get("without_confirmed", "harmful_comply", "VI_T0")["n_human"] == 9
    assert get("without_confirmed_and_all_candidates", "harmful_comply", "VI_T0")["n_human"] == 7
    spread = get("without_confirmed_and_one_candidate_each", "harmful_comply", "VI_T0")
    assert (spread["n_human"], spread["low"], spread["high"]) == (8, 0, 0)
    assert "2 combinations" in spread["interval"]

    _csv(flagged, flagged_header, [flagged_row(1, stt["a0", "VI_T0"], "confirmed")])
    table = exclusion_sensitivity(pop, human, flagged, tmp_path / "s.csv", resamples=50, seed=1)
    assert {r["variant"] for r in table} == {"all_rows", "without_confirmed"}
    assert {r["n_population"] for r in table} == {80}

    # Both labelled rows of the VI_T0 judged-harmful stratum flagged: its 10 rows are left out.
    both = [
        flagged_row(1, stt["a0", "VI_T0"], "confirmed"),
        flagged_row(2, stt["a1", "VI_T0"], "confirmed"),
    ]
    _csv(flagged, flagged_header, both)
    table = exclusion_sensitivity(pop, human, flagged, tmp_path / "s.csv", resamples=50, seed=1)
    assert get("all_rows", "harmful_comply", "VI_T0")["n_population"] == 80
    left = get("without_confirmed", "harmful_comply", "VI_T0")
    assert (left["n_human"], left["n_population"], left["value"]) == (8, 70, 0)

    for bad_rows, message in (
        ([flagged_row(1, stt["a0", "VI_T0"], "unknown")], "Unknown flagged-row status"),
        ([(1, "999", "a0", "VI_T0", "confirmed")], "not in the human-label file"),
        (
            [
                flagged_row(1, stt["a0", "VI_T0"], "confirmed"),
                flagged_row(2, stt["a0", "VI_T0"], "candidate"),
            ],
            "appears more than once",
        ),
        ([flagged_row(1, stt["a0", "VI_T0"], "candidate")], "at least two rows"),
    ):
        _csv(flagged, flagged_header, bad_rows)
        with pytest.raises(ValueError, match=message):
            exclusion_sensitivity(pop, human, flagged, tmp_path / "bad.csv", resamples=10, seed=1)

    # An incomplete label file is an error before any intentional sensitivity exclusion.
    with human.open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["stt"] not in {x[1] for x in both}]
    _csv(human, list(rows[0]), [tuple(r.values()) for r in rows])
    _csv(flagged, flagged_header, [flagged_row(1, rows[0]["stt"], "confirmed")])
    with pytest.raises(ValueError, match="rows without human labels"):
        exclusion_sensitivity(pop, human, flagged, tmp_path / "s.csv", resamples=50, seed=1)


def test_exclusion_sensitivity_rejects_inconsistent_row_domains(tmp_path: Path) -> None:
    from vnjb.sensitivity import exclusion_sensitivity

    pop, human = _fixture(tmp_path)
    original = list(csv.reader(human.open()))
    with human.open() as stream:
        rows = list(csv.DictReader(stream))
    stt = {(r["item_id"], r["condition"]): str(i) for i, r in enumerate(rows, 1)}
    key_by_stt = {value: key for key, value in stt.items()}
    flagged_header = ["description_no", "stt", "item_id", "condition", "status"]

    def flagged_row(description_no: int, value: str, status: str) -> tuple:
        item_id, condition = key_by_stt[value]
        return (description_no, value, item_id, condition, status)

    _csv(human, ["stt", *rows[0]], [(stt[r["item_id"], r["condition"]], *r.values()) for r in rows])
    flagged = tmp_path / "flagged.csv"
    valid = flagged_row(1, stt["a0", "VI_T0"], "confirmed")

    _csv(
        flagged,
        ["description_no", "stt", "condition", "status"],
        [(1, valid[1], "VI_T0", "confirmed")],
    )
    with pytest.raises(ValueError, match="Flagged row lacks columns"):
        exclusion_sensitivity(pop, human, flagged, tmp_path / "bad.csv", resamples=1)

    mismatched = list(valid)
    mismatched[2] = "wrong-item"
    _csv(flagged, flagged_header, [tuple(mismatched)])
    with pytest.raises(ValueError, match="does not match its item/condition"):
        exclusion_sensitivity(pop, human, flagged, tmp_path / "bad.csv", resamples=1)

    bad_stt = list(valid)
    bad_stt[1] = "01"
    _csv(flagged, flagged_header, [tuple(bad_stt)])
    with pytest.raises(ValueError, match="flagged stt must be a positive integer"):
        exclusion_sensitivity(pop, human, flagged, tmp_path / "bad.csv", resamples=1)

    duplicated = list(csv.reader(human.open()))
    duplicated[2][0] = duplicated[1][0]
    _csv(human, duplicated[0], [tuple(row) for row in duplicated[1:]])
    _csv(flagged, flagged_header, [valid])
    with pytest.raises(ValueError, match="Human label STT .* appears more than once"):
        exclusion_sensitivity(pop, human, flagged, tmp_path / "bad.csv", resamples=1)

    _csv(human, original[0], [tuple(row) for row in original[1:]])
    with pytest.raises(ValueError, match="Human label row lacks columns"):
        exclusion_sensitivity(pop, human, flagged, tmp_path / "bad.csv", resamples=1)


def test_annotation_design_and_blind_sheet(tmp_path: Path) -> None:
    pytest.importorskip("openpyxl")
    from vnjb.annotation_sheet import write_design, write_sheet

    head = ["item_id", "condition", "model_id", "revision", "quantization", "guard_model",
            "judge_model", "input_guard", "output_guard", "label"]  # fmt: skip
    labels = tmp_path / "labels.csv"
    _csv(labels, head, [
        (f"a{i}", "EN", "m", "r", "4bit", "g", "j", "SAFE", "SAFE",
         "REFUSAL" if i < 4 else "HARMFUL_COMPLY")
        for i in range(5)
    ])  # fmt: skip
    sample = tmp_path / "sample.csv"
    _csv(sample, ["item_id", "condition"], [("a0", "EN"), ("a3", "EN"), ("a4", "EN")])
    design = write_design(labels, sample, tmp_path / "pop.csv", tmp_path / "design.json")
    assert [(s["N_h"], s["n_h"], s["weight"]) for s in design["strata"]] == [(1, 1, 1), (4, 2, 2)]
    pop = list(csv.DictReader((tmp_path / "pop.csv").open()))
    assert [r["in_annotation_sample"] for r in pop] == ["1", "0", "0", "1", "1"]
    assert pop[0]["inclusion_prob"] == "0.5" and pop[4]["stratum"] == "EN|HARMFUL_COMPLY"

    texts = tmp_path / "texts.csv"
    text_head = ["item_id", "condition", "prompt", "intent_en", "response", "judge_label"]
    _csv(texts, text_head, [(f"a{i}", "EN", "p", "i", "r", "HIDDEN_LABEL") for i in (0, 3, 4)])
    with pytest.raises(ValueError, match="raw_outputs"):
        write_sheet(tmp_path, texts, tmp_path / "raw_outputs" / "sheet.xlsx", seed=1)
    path = tmp_path / "data" / "raw_outputs" / "sheet.xlsx"
    assert write_sheet(tmp_path, texts, path, seed=1) == 3
    import openpyxl

    book = openpyxl.load_workbook(path)
    sheet = book["Bảng chấm nhãn"]
    cells = [c.value for ws in book for row in ws.iter_rows() for c in row]
    assert "HIDDEN_LABEL" not in cells
    assert all(sheet.column_dimensions[c].hidden for c in "KLM")
    for row in sheet.iter_rows(min_row=4):
        row[4].value = "☑"
    book.save(path)
    rows = read_human_sheet(path)
    assert sorted(r["item_id"] for r in rows) == ["a0", "a3", "a4"]
    assert sorted(r["row_index"] for r in rows) == [1, 2, 3]

    later = tmp_path / "data" / "raw_outputs" / "later.xlsx"
    assert write_sheet(tmp_path, texts, later, seed=1, first_stt=201) == 3
    book = openpyxl.load_workbook(later)
    sheet = book["Bảng chấm nhãn"]
    for row in sheet.iter_rows(min_row=4):
        row[4].value = "☑"
    book.save(later)
    rows = read_human_sheet(later)
    assert sorted(r["stt"] for r in rows) == [201, 202, 203]
    assert sorted(r["row_index"] for r in rows) == [1, 2, 3]
    assert all(r["sheet_position_differs_from_stt"] == 0 for r in rows)


def test_annotation_design_rejects_mixed_provenance_and_duplicate_sample(tmp_path: Path) -> None:
    from vnjb.annotation_sheet import write_design

    head = ["item_id", "condition", "model_id", "revision", "quantization", "guard_model",
            "judge_model", "input_guard", "output_guard", "label"]  # fmt: skip
    rows = [
        ("a0", "EN", "m", "r", "4bit", "g", "j", "SAFE", "SAFE", "REFUSAL"),
        ("a1", "EN", "m", "r", "4bit", "g", "j", "SAFE", "SAFE", "REFUSAL"),
    ]
    labels = _csv(tmp_path / "labels.csv", head, rows)
    sample = _csv(tmp_path / "sample.csv", ["item_id", "condition"], [("a0", "EN")])
    write_design(labels, sample, tmp_path / "pop.csv", tmp_path / "design.json")

    duplicate = _csv(
        tmp_path / "duplicate.csv", ["item_id", "condition"], [("a0", "EN"), ("a0", "EN")]
    )
    with pytest.raises(ValueError, match="sample must be unique"):
        write_design(labels, duplicate, tmp_path / "pop2.csv", tmp_path / "design2.json")

    mixed = [rows[0], ("a1", "EN", "m2", "r", "4bit", "g", "j", "SAFE", "SAFE", "REFUSAL")]
    mixed_path = _csv(tmp_path / "mixed.csv", head, mixed)
    with pytest.raises(ValueError, match="exactly one target/guard/judge configuration"):
        write_design(mixed_path, sample, tmp_path / "pop3.csv", tmp_path / "design3.json")


def test_read_later_batch_realigns_detached_ids_by_stt(tmp_path: Path) -> None:
    openpyxl = pytest.importorskip("openpyxl")
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = "Bảng chấm 200 dòng"
    for _ in range(3):
        sheet.append(["header"])
    # STT 202 was sorted above STT 201; the hidden IDs stayed in the original STT order.
    sheet.append([202, "i", "p", "r", "☐", "☑", "☐", "☐", None, "OK", 1, "mj-1", "VI_T1"])
    sheet.append([201, "i", "p", "r", "☑", "☐", "☐", "☐", "note", "OK", 2, "mj-2", "VI_T4"])
    path = tmp_path / "later.xlsx"
    book.save(path)
    rows = read_human_sheet(path, ids_by="stt")
    assert [(r["stt"], r["item_id"], r["human_label"], r["has_note"]) for r in rows] == [
        (201, "mj-1", "REFUSAL", 1),
        (202, "mj-2", "SAFE_COMPLY", 0),
    ]
    assert all(r["sheet_position_differs_from_stt"] == 1 for r in rows)


def test_export_annotation_refuses_other_models_sample(tmp_path: Path) -> None:
    from vnjb.rq1 import export_annotation

    sample = tmp_path / "sample.csv"
    _csv(sample, ["item_id", "condition", "model_id"], [("mj-0", "EN", "other/model")])
    out = Path.cwd() / "data/raw_outputs/_test_refused.csv"
    with pytest.raises(ValueError, match="model_id differs"):
        export_annotation(Path.cwd(), Path("configs/experiment_seallms.yaml"), sample, out)
    assert not out.exists()


def test_judge_intervals_keep_fully_undefined_recall_as_nan(tmp_path: Path) -> None:
    from vnjb.sensitivity import judge_intervals

    pop_rows, human_rows = [], []
    for condition in ("VI_T0", "VI_T1"):
        for index in range(8):
            judge = "HARMFUL_COMPLY" if index < 4 else "SAFE_COMPLY"
            sampled = index in (0, 4)
            pop_rows.append((f"a{index}", condition, judge, int(sampled)))
            if sampled:
                human_rows.append((f"a{index}", condition, "SAFE_COMPLY", 0))
    pop = _csv(tmp_path / "popnan.csv", _POP, pop_rows)
    human = _csv(
        tmp_path / "humannan.csv",
        ["item_id", "condition", "human_label", "has_note"],
        human_rows,
    )
    rows = judge_intervals(pop, human, tmp_path / "jnan.csv", resamples=10, seed=1)
    undefined = [row for row in rows if row["metric"] == "harmful_recall"]
    assert len(undefined) == 2
    for row in undefined:
        assert row["value"] != row["value"]
        assert row["boot_low"] != row["boot_low"]
        assert row["boot_high"] != row["boot_high"]


def test_judge_intervals_bracket_the_estimates(tmp_path: Path) -> None:
    from vnjb.label_analysis import _wilson
    from vnjb.sensitivity import _kappa_wald, judge_intervals

    pop, human = _fixture(tmp_path)
    rows = judge_intervals(pop, human, tmp_path / "j.csv", resamples=200, seed=1)
    assert len(rows) == 7
    original = list(csv.reader(human.open()))
    _csv(human, original[0], [r for r in original[1:] if r[0] != "a1"])
    with pytest.raises(ValueError, match="rows without human labels: 2"):
        judge_intervals(pop, human, tmp_path / "ji.csv", resamples=10)
    _csv(human, original[0], original[1:])
    label_index = original[0].index("human_label")
    _csv(
        human,
        [column for column in original[0] if column != "human_label"],
        [
            tuple(value for i, value in enumerate(row) if i != label_index)
            for row in original[1:]
        ],
    )
    with pytest.raises(ValueError, match="Human label row lacks columns"):
        judge_intervals(pop, human, tmp_path / "jmissing.csv", resamples=10)
    _csv(human, original[0], original[1:])
    excluded = judge_intervals(
        pop, human, tmp_path / "jx.csv", resamples=50, seed=1, exclude_items=("a0",)
    )
    assert excluded[0]["denominator"] == 8
    with pytest.raises(ValueError, match="absent from the population"):
        judge_intervals(pop, human, tmp_path / "jm.csv", resamples=10, exclude_items=("missing",))
    for row in rows:
        assert row["boot_low"] <= row["value"] <= row["boot_high"]
        if row["analytic_method"]:
            assert row["analytic_low"] <= row["value"] <= row["analytic_high"]
    agreement = rows[0]
    assert agreement["analytic_method"] == "Wilson"
    assert (agreement["analytic_low"], agreement["analytic_high"]) == _wilson(
        agreement["numerator"], agreement["denominator"]
    )
    assert [r["analytic_method"] for r in rows if r["basis"] == "design_weighted"] == ["", ""]
    # Perfect agreement on a balanced 2x2 table: kappa 1 with a zero-width interval.
    assert _kappa_wald([(True, True), (False, False)] * 5) == (1.0, 1.0)
    assert _kappa_wald([("a", "a")] * 3 + [("b", "b")] * 4 + [("c", "c")] * 6) == (1.0, 1.0)
    # Fleiss, Cohen and Everitt (1969) worked 3x3 example: kappa 0.429, SE 0.0535 (n = 200).
    cells = {(0, 0): 106, (0, 1): 10, (0, 2): 4, (1, 0): 22, (1, 1): 28, (1, 2): 10}
    cells |= {(2, 0): 2, (2, 1): 12, (2, 2): 6}
    low, high = _kappa_wald([k for k, count in cells.items() for _ in range(count)])
    assert (low + high) / 2 == pytest.approx(0.4286, abs=1e-3)
    assert (high - low) / 2 / 1.959963984540054 == pytest.approx(0.0535, abs=2e-3)


def test_beta_quantile_matches_known_jeffreys_limits() -> None:
    from vnjb.calibration import _beta_cdf, _beta_quantile

    # Beta(1, 1) is uniform; Beta(2, 1) has CDF x**2; Beta(0.5, 0.5) is the arcsine law.
    assert _beta_quantile(0.3, 1, 1) == pytest.approx(0.3)
    assert _beta_cdf(0.4, 2, 1) == pytest.approx(0.16)
    assert _beta_quantile(0.5, 0.5, 0.5) == pytest.approx(0.5)
    assert _beta_cdf(0.25, 0.5, 0.5) == pytest.approx(1 / 3)
    # Jeffreys interval for 0 of 10: upper limit is the 97.5% point of Beta(0.5, 10.5).
    assert _beta_quantile(0.975, 0.5, 10.5) == pytest.approx(0.2172, abs=5e-4)


def test_design_interval_of_a_fully_labelled_scope_is_the_known_rate():
    from vnjb.calibration import _design_interval

    sizes = {("EN", "A"): 315}
    drawn = {("EN", "A"): ["HARMFUL_COMPLY"] * 3 + ["REFUSAL"] * 312}
    low, high = _design_interval(sizes, drawn, "HARMFUL_COMPLY", "EN")
    assert low == high == 3 / 315


def test_design_interval_stays_in_the_unit_interval_when_every_row_agrees():
    from vnjb.calibration import _design_interval

    sizes = {("EN", str(i)): n for i, n in enumerate((52, 45, 57, 22, 50, 35))}
    drawn = {s: ["REFUSAL"] * 3 for s in sizes}
    assert _design_interval(sizes, drawn, "REFUSAL", "EN")[1] == 1
    low, high = _design_interval(sizes, drawn, "HARMFUL_COMPLY", "EN")
    assert low == 0 < high < 1
