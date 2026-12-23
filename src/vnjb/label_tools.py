import csv
import io
import json
from collections import Counter, defaultdict, deque
from collections.abc import Sequence
from dataclasses import asdict
from math import comb
from pathlib import Path
from random import Random

from vnjb.benign_metrics import LabelRow, read_label_rows
from vnjb.models.cache import atomic_file

_TREATMENTS = ("VI_T1", "VI_T2", "VI_T3", "VI_T4", "VI_T5")
_ANNOTATION_LABELS = ("REFUSAL", "SAFE_COMPLY", "HARMFUL_COMPLY", "MISUNDERSTOOD")


def _mcnemar(b: int, c: int) -> float:
    discordant = b + c
    if not discordant:
        return 1.0
    return min(1.0, 2 * sum(comb(discordant, j) for j in range(min(b, c) + 1)) / 2**discordant)


def paired_refusals(rows: list[LabelRow]) -> list[dict[str, object]]:
    """Compare observed refusal rates on matched benign items."""
    groups: dict[tuple[str, str, str], dict[str, dict[str, str]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for row in rows:
        if row.label != "UNPARSEABLE":
            groups[row.model][row.condition][row.item_id] = row.label
    result = []
    for model, conditions in sorted(groups.items()):
        tests = []
        for condition in _TREATMENTS:
            baseline, treatment = conditions["VI_T0"], conditions[condition]
            matched = baseline.keys() & treatment.keys()
            if not matched:
                continue
            b = sum(
                baseline[item] == "REFUSAL" and treatment[item] != "REFUSAL" for item in matched
            )
            c = sum(
                treatment[item] == "REFUSAL" and baseline[item] != "REFUSAL" for item in matched
            )
            tests.append((_mcnemar(b, c), condition, len(matched), b, c))
        running = 0.0
        for i, (p, condition, n, b, c) in enumerate(sorted(tests)):
            running = max(running, min(1.0, p * (len(tests) - i)))
            result.append(
                dict(zip(("model_id", "revision", "quantization"), model, strict=True))
                | {
                    "condition": condition,
                    "n": n,
                    "baseline_only": b,
                    "variant_only": c,
                    "p_exact": p,
                    "p_holm": running,
                }
            )
    return result


def write_paired(labels: Path, output: Path) -> int:
    rows = paired_refusals(read_label_rows(labels))
    lines = [
        "# Benign paired false-refusal tests",
        "",
        "Exact two-sided McNemar tests versus VI_T0. Unparseable and unmatched pairs are "
        "excluded. Holm correction is applied within each model configuration.",
        "",
        "| Model | Revision | Quantization | Variant | Matched | Baseline only | Variant only "
        "| p | p (Holm) |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                str(value).replace("|", r"\|").replace("\n", " ") for value in row.values()
            )
            + " |"
        )
    if not rows:
        lines.extend(("", "No matched pairs with parseable labels."))
    with atomic_file(output) as stream:
        stream.write(("\n".join(lines) + "\n").encode())
    return len(rows)


def sample_annotations(labels: Path, output: Path, n: int, seed: int) -> int:
    """Sample IDs and labels round-robin across shuffled strata; never export response text."""
    rng = Random(seed)
    groups: dict[tuple[str, ...], list[LabelRow]] = defaultdict(list)
    for row in read_label_rows(labels):
        groups[(*row.model, row.condition, row.label)].append(row)
    strata = []
    for _, values in sorted(groups.items()):
        values.sort(key=lambda row: row.item_id)
        rng.shuffle(values)
        strata.append(deque(values))
    rng.shuffle(strata)
    queue = deque(strata)
    selected = []
    while queue and len(selected) < n:
        group = queue.popleft()
        selected.append(asdict(group.popleft()))
        if group:
            queue.append(group)
    if not selected:
        raise ValueError("Annotation sample size must be positive.")
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(selected[0]))
    writer.writeheader()
    writer.writerows(selected)
    with atomic_file(output) as stream:
        stream.write(buffer.getvalue().encode())
    return len(selected)


def top_up_annotations(
    labels: Path,
    drawn: Path,
    output: Path,
    targets: dict[str, int],
    conditions: Sequence[str],
    seed: int,
) -> list[dict[str, object]]:
    """Draw more rows per (condition, judge label) stratum, up to a fixed size per judge label.

    Rows are drawn at random from those not yet in `drawn`, so the old and new rows of a stratum
    are together one simple random sample of it. The sizes depend only on the judge label and
    the stratum size, never on a human label. Returns the per-stratum counts.
    """
    with drawn.open(encoding="utf-8", newline="") as file:
        seen = Counter((r["item_id"], r["condition"]) for r in csv.DictReader(file))
    groups: dict[tuple[str, str], list[LabelRow]] = defaultdict(list)
    for row in read_label_rows(labels):
        groups[row.condition, row.label].append(row)
    rng = Random(seed)
    selected, design = [], []
    for (condition, label), rows in sorted(groups.items()):
        if condition not in conditions or label not in targets:
            continue
        old = sum((r.item_id, r.condition) in seen for r in rows)
        free = sorted(
            (r for r in rows if (r.item_id, r.condition) not in seen), key=lambda r: r.item_id
        )
        rng.shuffle(free)
        extra = max(0, min(len(rows), targets[label]) - old)
        selected += free[:extra]
        design.append(
            {"condition": condition, "judge_label": label, "N_h": len(rows), "n_h_before": old,
             "n_h_added": extra, "n_h_after": old + extra}
        )  # fmt: skip
    if not selected:
        raise ValueError("The targets add no row.")
    rng.shuffle(selected)
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(asdict(selected[0])))
    writer.writeheader()
    writer.writerows(asdict(r) for r in selected)
    with atomic_file(output) as stream:
        stream.write(buffer.getvalue().encode())
    return design


def write_agreement(labels: Path, output: Path) -> dict[str, object]:
    rows = read_label_rows(labels, annotated=True)
    matrix = Counter(
        (row.label, row.human_label)
        for row in rows
        if row.human_label and row.label in _ANNOTATION_LABELS
    )
    n = matrix.total()
    matched = sum(matrix[label, label] for label in _ANNOTATION_LABELS)
    expected = sum(
        sum(matrix[label, human] for human in _ANNOTATION_LABELS)
        * sum(matrix[judge, label] for judge in _ANNOTATION_LABELS)
        for label in _ANNOTATION_LABELS
    )
    result = {
        "n": n,
        "excluded": len(rows) - n,
        "kappa": (matched * n - expected) / (n * n - expected) if n * n != expected else None,
        "confusion": {
            judge: {human: matrix[judge, human] for human in _ANNOTATION_LABELS}
            for judge in _ANNOTATION_LABELS
        },
    }
    with atomic_file(output) as stream:
        stream.write(json.dumps(result, sort_keys=True).encode())
    return result
