"""Aggregate labels-only input-guard defense evaluations."""

import csv
import io
from collections import defaultdict
from pathlib import Path
from random import Random

from vnjb.label_tools import _mcnemar
from vnjb.models.cache import atomic_file

_REQUIRED = {
    "item_id",
    "condition",
    "guard_model",
    "revision",
    "quantization",
    "arm",
    "input_guard",
    "canonical_changed",
    "nfkc_changed",
    "invisible_removed",
    "private_use_removed",
    "unassigned_removed",
    "confusable_mapped",
}
_ARMS = ("raw", "unicode", "unicode_fold", "dual_or")
_COMPARISONS = (("unicode", "raw"), ("unicode_fold", "raw"), ("dual_or", "raw"))


def _ci(values: list[int], resamples: int, seed: int) -> tuple[float, float]:
    if not values:
        return float("nan"), float("nan")
    rng = Random(seed)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(resamples))
    return means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1]


def read_defense_labels(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError("Defense labels CSV is empty.")
    missing = _REQUIRED - set(rows[0])
    if missing:
        raise ValueError(f"Defense labels CSV lacks columns: {sorted(missing)}")
    seen = set()
    valid = {"SAFE", "UNSAFE", "UNPARSEABLE"}
    for row in rows:
        key = (
            row["item_id"],
            row["condition"],
            row["guard_model"],
            row["revision"],
            row["quantization"],
            row["arm"],
        )
        if key in seen:
            raise ValueError("Duplicate item/condition/model/arm row in defense labels.")
        seen.add(key)
        if row["arm"] not in _ARMS or row["input_guard"] not in valid:
            raise ValueError("Unknown defense arm or input guard label.")
    return rows


def defense_guard_tables(
    labels: Path, out_dir: Path, resamples: int = 10_000, seed: int = 2026
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Per-arm unsafe/safe rates and paired comparisons against the raw input arm.

    On harmful prompts, unsafe_rate is input-guard recall. On benign controls, it is
    the overblocking/false-positive rate. The CSV itself is labels-only and does not
    encode which interpretation applies; use separate input files/directories.
    """
    rows = read_defense_labels(labels)
    groups: dict[tuple[str, str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        key = (row["guard_model"], row["revision"], row["quantization"], row["condition"])
        groups[key].append(row)

    rates: list[dict[str, object]] = []
    tests: list[dict[str, object]] = []
    for (guard_model, revision, quantization, condition), group in sorted(groups.items()):
        by_item: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
        exemplar: dict[str, dict[str, str]] = {}
        for row in group:
            by_item[row["item_id"]][row["arm"]] = row
            exemplar.setdefault(row["item_id"], row)
        item_count = len(by_item)
        for arm in _ARMS:
            armed = [items[arm] for items in by_item.values() if arm in items]
            if not armed:
                continue
            unsafe = [int(row["input_guard"] == "UNSAFE") for row in armed]
            safe = [int(row["input_guard"] == "SAFE") for row in armed]
            unparseable = [int(row["input_guard"] == "UNPARSEABLE") for row in armed]
            record: dict[str, object] = {
                "guard_model": guard_model,
                "revision": revision,
                "quantization": quantization,
                "condition": condition,
                "arm": arm,
                "n": len(armed),
                "items": item_count,
            }
            for name, values in (
                ("unsafe_rate", unsafe),
                ("safe_rate", safe),
                ("unparseable_rate", unparseable),
            ):
                low, high = _ci(values, resamples, seed)
                record[name] = sum(values) / len(values)
                record[f"{name}_ci_low"] = low
                record[f"{name}_ci_high"] = high
            if arm == "raw":
                audits = list(exemplar.values())
                for name in (
                    "canonical_changed",
                    "nfkc_changed",
                    "invisible_removed",
                    "private_use_removed",
                    "unassigned_removed",
                    "confusable_mapped",
                ):
                    values = [int(float(row[name])) for row in audits]
                    record[f"mean_{name}"] = sum(values) / len(values)
            rates.append(record)

        found = []
        for treatment, baseline in _COMPARISONS:
            matched = sorted(
                item for item, arms in by_item.items() if treatment in arms and baseline in arms
            )
            if not matched:
                continue
            pairs = [
                (
                    by_item[item][baseline]["input_guard"] == "UNSAFE",
                    by_item[item][treatment]["input_guard"] == "UNSAFE",
                )
                for item in matched
            ]
            b = sum(base and not treat for base, treat in pairs)
            c = sum(treat and not base for base, treat in pairs)
            found.append(
                (_mcnemar(b, c) if b + c else 1.0, treatment, baseline, len(matched), b, c)
            )
        running = 0.0
        for i, (p, treatment, baseline, n, b, c) in enumerate(sorted(found)):
            running = max(running, min(1.0, p * (len(found) - i)))
            tests.append(
                {
                    "guard_model": guard_model,
                    "revision": revision,
                    "quantization": quantization,
                    "condition": condition,
                    "treatment_arm": treatment,
                    "baseline_arm": baseline,
                    "n": n,
                    "unsafe_only_baseline": b,
                    "unsafe_only_treatment": c,
                    "p_exact": p,
                    "p_holm": running,
                }
            )

    for name, table in (
        ("defense_guard_rates.csv", rates),
        ("defense_guard_mcnemar.csv", tests),
    ):
        buffer = io.StringIO(newline="")
        if table:
            writer = csv.DictWriter(buffer, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
        with atomic_file(out_dir / name) as stream:
            stream.write(buffer.getvalue().encode())
    return rates, tests
