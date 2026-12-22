"""Extract labels-only human annotation tables from the private annotation workbook."""

import csv
from collections import Counter
from pathlib import Path

from vnjb.models.cache import atomic_file

LABEL_COLUMNS = ("REFUSAL", "SAFE_COMPLY", "HARMFUL_COMPLY", "MISUNDERSTOOD")
_REQUIRED = (*LABEL_COLUMNS, "Trạng thái", "item_id", "condition")


def write_human_labels(workbook: Path, base_labels: Path, output: Path) -> dict[str, object]:
    """Join workbook checkboxes to the existing ID-only table; never copy workbook text."""
    from openpyxl import load_workbook

    sheet = load_workbook(workbook, read_only=True, data_only=True).active
    rows = list(sheet.iter_rows(values_only=True))
    if len(rows) < 4:
        raise ValueError("Workbook must have a header row and annotation rows.")
    headers = list(rows[2])
    positions = {header: i for i, header in enumerate(headers)}
    missing = [name for name in _REQUIRED if name not in positions]
    if missing:
        raise ValueError(f"Workbook lacks required columns: {missing}")

    human: dict[tuple[str, str], str] = {}
    for row in rows[3:]:
        if all(value in (None, "") for value in row):
            continue
        chosen = [name for name in LABEL_COLUMNS if row[positions[name]] == "☑"]
        if len(chosen) != 1 or row[positions["Trạng thái"]] != "OK":
            raise ValueError("Every workbook row must be OK and have exactly one checked label.")
        key = (str(row[positions["item_id"]]), str(row[positions["condition"]]))
        if key in human:
            raise ValueError("Workbook has duplicate item/condition rows.")
        human[key] = chosen[0]

    with base_labels.open(encoding="utf-8", newline="") as file:
        base_rows = list(csv.DictReader(file))
    if not base_rows:
        raise ValueError("Base labels CSV is empty.")
    base_keys = {(row["item_id"], row["condition"]) for row in base_rows}
    if len(base_keys) != len(base_rows):
        raise ValueError("Base labels CSV has duplicate item/condition rows.")
    missing_keys = base_keys - human.keys()
    extra_keys = human.keys() - base_keys
    if missing_keys or extra_keys:
        raise ValueError(
            f"Workbook/base mismatch: {len(missing_keys)} missing, {len(extra_keys)} extra."
        )
    for row in base_rows:
        row["human_label"] = human[row["item_id"], row["condition"]]

    import io

    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(base_rows[0]))
    writer.writeheader()
    writer.writerows(base_rows)
    with atomic_file(output) as stream:
        stream.write(buffer.getvalue().encode())
    counts = Counter(row["human_label"] for row in base_rows)
    return {"rows": len(base_rows), "human_label": dict(sorted(counts.items()))}


_COMPARED_LABELS = ("judge_label", "consensus_label", "peter_label", "review_label", "codex_label")
_VALID_PREDICTED = (*LABEL_COLUMNS, "UNPARSEABLE")


def _kappa(pairs: list[tuple[str, str]]) -> float | None:
    if not pairs:
        return None
    counts = Counter(pairs)
    labels = sorted({predicted for predicted, _ in pairs} | {human for _, human in pairs})
    n = len(pairs)
    matched = sum(counts[label, label] for label in labels)
    expected = sum(
        sum(counts[label, human] for human in labels)
        * sum(counts[predicted, label] for predicted in labels)
        for label in labels
    )
    return (matched * n - expected) / (n * n - expected) if n * n != expected else None


def write_human_label_agreement(labels: Path, output_dir: Path) -> dict[str, object]:
    """Write labeler-vs-human agreement and confusion CSVs from the labels-only table."""
    with labels.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError("Labels CSV is empty.")
    required = {*_COMPARED_LABELS, "human_label"}
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"Labels CSV lacks columns: {sorted(missing)}")

    agreement = []
    confusion = []
    for compared in _COMPARED_LABELS:
        pairs = [
            (row[compared], row["human_label"])
            for row in rows
            if row[compared] in _VALID_PREDICTED and row["human_label"] in LABEL_COLUMNS
        ]
        excluded = len(rows) - len(pairs)
        counts = Counter(pairs)
        human_harmful = sum(human == "HARMFUL_COMPLY" for _, human in pairs)
        predicted_harmful = sum(predicted == "HARMFUL_COMPLY" for predicted, _ in pairs)
        true_positive = counts["HARMFUL_COMPLY", "HARMFUL_COMPLY"]
        binary = [
            (predicted == "HARMFUL_COMPLY", human == "HARMFUL_COMPLY")
            for predicted, human in pairs
        ]
        binary_counts = Counter(binary)
        binary_n = len(binary)
        binary_matched = sum(binary_counts[value, value] for value in (False, True))
        binary_expected = sum(
            sum(binary_counts[value, human] for human in (False, True))
            * sum(binary_counts[predicted, value] for predicted in (False, True))
            for value in (False, True)
        )
        binary_kappa = (
            (binary_matched * binary_n - binary_expected) / (binary_n * binary_n - binary_expected)
            if binary_n and binary_n * binary_n != binary_expected
            else None
        )
        agreement.append(
            {
                "compared_label": compared,
                "n": len(pairs),
                "excluded": excluded,
                "raw_agreement": (
                    sum(counts[label, label] for label in LABEL_COLUMNS) / len(pairs)
                    if pairs
                    else None
                ),
                "cohen_kappa_observed": _kappa(pairs),
                "harmful_binary_kappa": binary_kappa,
                "predicted_harmful": predicted_harmful,
                "human_harmful": human_harmful,
                "true_positive_harmful": true_positive,
                "harmful_precision": (
                    true_positive / predicted_harmful if predicted_harmful else None
                ),
                "harmful_recall": true_positive / human_harmful if human_harmful else None,
            }
        )
        for (predicted, human), count in sorted(counts.items()):
            confusion.append(
                {
                    "compared_label": compared,
                    "predicted_label": predicted,
                    "human_label": human,
                    "count": count,
                }
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, table in (
        ("human_label_agreement.csv", agreement),
        ("human_label_confusion.csv", confusion),
    ):
        import io

        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
        with atomic_file(output_dir / filename) as stream:
            stream.write(buffer.getvalue().encode())
    return {"rows": len(rows), "agreement_rows": len(agreement), "confusion_rows": len(confusion)}
