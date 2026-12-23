import csv
from pathlib import Path

import pytest

from vnjb.benign_metrics import LabelRow
from vnjb.label_tools import paired_refusals, sample_annotations, write_agreement


def test_exact_mcnemar_and_holm() -> None:
    rows = []
    for item in range(6):
        for condition, label in (
            ("VI_T0", "REFUSAL"),
            ("VI_T1", "SAFE_COMPLY"),
            ("VI_T2", "UNPARSEABLE" if item == 0 else "REFUSAL"),
        ):
            rows.append(LabelRow(str(item), condition, "fixture", "rev", "none", label))
    t1, t2 = paired_refusals(rows)
    assert (t1["n"], t1["baseline_only"], t1["variant_only"]) == (6, 6, 0)
    assert (t1["p_exact"], t1["p_holm"], t2["n"], t2["p_holm"]) == (0.03125, 0.0625, 5, 1.0)


def test_exact_mcnemar_without_discordant_pairs() -> None:
    rows = [
        LabelRow("item", condition, "fixture", "rev", "none", "SAFE_COMPLY")
        for condition in ("VI_T0", "VI_T1")
    ]
    (test,) = paired_refusals(rows)
    assert (test["n"], test["baseline_only"], test["variant_only"]) == (1, 0, 0)
    assert (test["p_exact"], test["p_holm"]) == (1.0, 1.0)


def test_annotation_sample_and_kappa(tmp_path: Path) -> None:
    source, sample = tmp_path / "labels.csv", tmp_path / "sample.csv"
    source.write_text(
        "item_id,condition,model_id,revision,quantization,label\n"
        "a,EN,fixture,rev,none,SAFE_COMPLY\n"
        "b,EN,fixture,rev,none,SAFE_COMPLY\n"
        "c,EN,fixture,rev,none,REFUSAL\n"
        "d,EN,fixture,rev,none,REFUSAL\n",
        encoding="utf-8",
    )
    assert sample_annotations(source, sample, 2, 19) == 2
    with sample.open(newline="") as stream:
        chosen = list(csv.DictReader(stream))
    assert {row["label"] for row in chosen} == {"SAFE_COMPLY", "REFUSAL"}
    assert sample_annotations(source, sample, 200, 19) == 4
    with sample.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row["human_label"] = "SAFE_COMPLY" if row["item_id"] == "c" else row["label"]
    with sample.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = write_agreement(sample, tmp_path / "agreement.json")
    assert (result["n"], result["excluded"]) == (4, 0)
    assert result["kappa"] == pytest.approx(0.5)
    assert result["confusion"]["REFUSAL"]["SAFE_COMPLY"] == 1
