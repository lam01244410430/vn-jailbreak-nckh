"""Sensitivity of the human-calibrated results to leaving out flagged annotation rows."""

import csv
import tempfile
from collections import defaultdict
from itertools import product
from pathlib import Path
from random import Random

from vnjb.calibration import (
    _design,
    _percentile,
    _rates,
    _read,
    _validate_input_rows,
    _validate_sample_coverage,
    _write,
    calibrate,
)
from vnjb.label_analysis import _HARMFUL, _kappa, _wilson, judge_reliability

_LABELS = ("HARMFUL_COMPLY", "MISUNDERSTOOD")
_FLAGGED_REQUIRED = {"description_no", "stt", "item_id", "condition", "status"}


def _positive_integer_text(value: str, field: str) -> None:
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{field} must be a positive integer, got {value!r}.") from None
    if number <= 0 or str(number) != value:
        raise ValueError(f"{field} must be a positive integer, got {value!r}.")


def _validate_sensitivity_inputs(
    population: list[dict[str, str]], human: list[dict[str, str]], marks: list[dict[str, str]]
) -> None:
    """Validate row schemas and cross-references before sensitivity rows may be dropped."""
    _validate_input_rows(population, human)
    human_by_stt = {}
    for row in human:
        if "stt" not in row:
            raise ValueError("Human label row lacks columns: ['stt'].")
        _positive_integer_text(row["stt"], "stt")
        if row["stt"] in human_by_stt:
            raise ValueError(f"Human label STT {row['stt']!r} appears more than once.")
        human_by_stt[row["stt"]] = row
    for mark in marks:
        missing = _FLAGGED_REQUIRED - set(mark)
        if missing:
            raise ValueError(f"Flagged row lacks columns: {sorted(missing)}.")
        _positive_integer_text(mark["stt"], "flagged stt")
        labelled = human_by_stt.get(mark["stt"])
        if labelled is not None and (
            mark["item_id"] != labelled["item_id"] or mark["condition"] != labelled["condition"]
        ):
            raise ValueError(f"Flagged STT {mark['stt']!r} does not match its item/condition.")


def _points(population: list[dict[str, str]], human: list[dict[str, str]]) -> dict[str, float]:
    """Point estimates only: calibrated rates, differences vs VI_T0 and judge reliability."""
    sizes, drawn = _design(population, human)
    conditions = sorted({s[0] for s in sizes})
    out = {}
    for label in _LABELS:
        share = {s: sum(x == label for x in v) / len(v) for s, v in drawn.items()}
        for scope, rate in _rates(sizes, share, conditions).items():
            out[f"{label.lower()}|{scope}"] = rate
    for c in conditions:
        if c.startswith("VI_T") and c != "VI_T0":
            out[f"harmful_comply_minus_vi_t0|{c}"] = (
                out[f"harmful_comply|{c}"] - out["harmful_comply|VI_T0"]
            )
    for row in judge_reliability(population, human):
        out[f"judge_{row['metric']}|{row['basis']}"] = row["value"]
    return out


def _judge_boot(
    population: list[dict[str, str]], human: list[dict[str, str]], resamples: int, seed: int
) -> dict[str, tuple[float, float]]:
    """Percentile intervals for the judge metrics, resampling human rows within strata."""
    judge = {(r["item_id"], r["condition"]): r["judge_label"] for r in population}
    sizes, _ = _design(population, human)
    strata: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for r in human:
        strata[r["condition"], judge[r["item_id"], r["condition"]]].append(r)
    keys = [
        f"judge_{row['metric']}|{row['basis']}" for row in judge_reliability(population, human)
    ]
    rng = Random(seed)
    draws: dict[str, list[float]] = {key: [] for key in keys}
    for _ in range(resamples):
        sample = []
        for s, rows in strata.items():
            sample += rows if len(rows) == sizes[s] else rng.choices(rows, k=len(rows))
        for row in judge_reliability(population, sample):
            if row["value"] == row["value"]:  # recall is NaN without a human HARMFUL_COMPLY row
                draws[f"judge_{row['metric']}|{row['basis']}"].append(row["value"])
    undefined = float("nan"), float("nan")
    return {key: _percentile(values) if values else undefined for key, values in draws.items()}


def _covered(population: list[dict[str, str]], human: list[dict[str, str]]) -> list[dict[str, str]]:
    """Population rows of the strata that still hold a human label.

    Leaving out flagged rows can empty a stratum (a one-row stratum whose only row is flagged).
    Its rate cannot be estimated, so the variant describes the population without that stratum.
    Rows deliberately left out of a surviving stratum are no longer part of its annotation
    sample; copy the rows so the original population table is not mutated.
    """
    stratum = {(r["item_id"], r["condition"]): (r["condition"], r["judge_label"])
               for r in population}  # fmt: skip
    labelled = {(r["item_id"], r["condition"]) for r in human}
    kept = {stratum[key] for key in labelled}
    covered = []
    for row in population:
        key = (row["item_id"], row["condition"])
        if stratum[key] not in kept:
            continue
        copied = dict(row)
        if key not in labelled:
            copied["in_annotation_sample"] = "0"
        covered.append(copied)
    return covered


def _full(
    population: list[dict[str, str]], human: list[dict[str, str]], resamples: int, seed: int
) -> dict[str, tuple[float, float, float, str]]:
    """Point estimate, interval and interval kind for every reported quantity."""
    with tempfile.TemporaryDirectory() as tmp:
        paths = Path(tmp) / "population.csv", Path(tmp) / "human.csv"
        for path, rows in zip(paths, (population, human), strict=True):
            with path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        rates, diffs = calibrate(*paths, Path(tmp), resamples, seed)
    out = {}
    for r in rates:
        for label in _LABELS:
            name = label.lower()
            for kind in ("boot", "jeffreys", "design"):
                if r[f"{name}_{kind}_low"] == "":
                    continue
                out[f"{name}|{r['condition']}", kind] = (
                    r[name],
                    r[f"{name}_{kind}_low"],
                    r[f"{name}_{kind}_high"],
                )
    for r in diffs:
        for kind in ("boot", "jeffreys"):
            out[f"harmful_comply_minus_vi_t0|{r['condition']}", kind] = (
                r["asr_minus_vi_t0"],
                r[f"{kind}_low"],
                r[f"{kind}_high"],
            )
    points = _points(population, human)
    for key, (low, high) in _judge_boot(population, human, resamples, seed).items():
        out[key, "boot"] = (points[key], low, high)
    return out


def _defined_min_max(values: list[float]) -> tuple[float, float, int]:
    """Min/max over defined point estimates and the number of undefined estimates."""
    defined = [value for value in values if value == value]
    undefined = len(values) - len(defined)
    if not defined:
        return float("nan"), float("nan"), undefined
    return min(defined), max(defined), undefined


def exclusion_sensitivity(
    population: Path,
    human: Path,
    flagged: Path,
    out: Path,
    resamples: int = 10_000,
    seed: int = 2026,
) -> list[dict[str, object]]:
    """Results with and without the flagged rows.

    `flagged` lists, per description, the matching sample rows: one `confirmed` row or several
    `candidate` rows of which exactly one is the flagged row. Full intervals are computed for
    the whole sample, without the confirmed rows, and without confirmed and all candidate rows;
    the range of point estimates covers every way of picking one candidate per description.
    Without candidate rows only the first two variants are written.
    """
    rows, marks, pop = _read(human), _read(flagged), _read(population)
    _validate_sensitivity_inputs(pop, rows, marks)
    _validate_sample_coverage(pop, rows)
    labelled_stts = {r["stt"] for r in rows}
    seen_stts = set()
    for mark in marks:
        if mark["status"] not in {"confirmed", "candidate"}:
            raise ValueError(f"Unknown flagged-row status {mark['status']!r}.")
        if not mark["description_no"].strip():
            raise ValueError("Every flagged row needs a description_no.")
        if mark["stt"] not in labelled_stts:
            raise ValueError(f"Flagged STT {mark['stt']!r} is not in the human-label file.")
        if mark["stt"] in seen_stts:
            raise ValueError(f"Flagged STT {mark['stt']!r} appears more than once.")
        seen_stts.add(mark["stt"])
    confirmed = {m["stt"] for m in marks if m["status"] == "confirmed"}
    groups: dict[str, list[str]] = defaultdict(list)
    for m in marks:
        if m["status"] == "candidate":
            groups[m["description_no"]].append(m["stt"])
    if singletons := sorted((d, stts) for d, stts in groups.items() if len(stts) < 2):
        raise ValueError(f"Candidate groups need at least two rows: {singletons[:5]}.")
    everything = confirmed | {s for g in groups.values() for s in g}
    table: list[dict[str, object]] = []
    for variant, dropped in (
        ("all_rows", set()),
        ("without_confirmed", confirmed),
        ("without_confirmed_and_all_candidates", everything),
    ):
        if variant.endswith("candidates") and not groups:
            continue
        kept = [r for r in rows if r["stt"] not in dropped]
        # Only an exclusion may empty a stratum; an incomplete label file still fails.
        covered = _covered(pop, kept) if dropped else pop
        for (key, kind), (value, low, high) in _full(covered, kept, resamples, seed).items():
            metric, scope = key.split("|")
            table.append(
                {
                    "variant": variant,
                    "n_human": len(kept),
                    "n_population": len(covered),
                    "metric": metric,
                    "scope": scope,
                    "value": value,
                    "low": low,
                    "high": high,
                    "interval": f"{kind} 95%",
                }
            )
    spread: dict[str, list[float]] = defaultdict(list)
    combos = list(product(*groups.values())) if groups else []
    for pick in combos:
        kept = [r for r in rows if r["stt"] not in confirmed | set(pick)]
        for key, value in _points(_covered(pop, kept), kept).items():
            spread[key].append(value)
    for key, values in spread.items():
        metric, scope = key.split("|")
        low, high, undefined_count = _defined_min_max(values)
        table.append(
            {
                "variant": "without_confirmed_and_one_candidate_each",
                "n_human": len(rows) - len(confirmed) - len(groups),
                "n_population": "",
                "metric": metric,
                "scope": scope,
                "value": "",
                "low": low,
                "high": high,
                "interval": (
                    f"min-max of defined point estimates over {len(combos)} combinations"
                    + (f"; {undefined_count} undefined" if undefined_count else "")
                ),
            }
        )
    _write(out, table)
    return table


def _kappa_wald(pairs: list[tuple[object, object]]) -> tuple[float, float]:
    """Large-sample 95% interval for Cohen's kappa (Fleiss, Cohen and Everitt 1969).

    The delta-method variance treats the chance agreement as estimated from the same sample.
    """
    n = len(pairs)
    cell: dict[tuple[object, object], float] = defaultdict(float)
    left: dict[object, float] = defaultdict(float)
    right: dict[object, float] = defaultdict(float)
    for a, b in pairs:
        cell[a, b] += 1 / n
        left[a] += 1 / n
        right[b] += 1 / n
    po = sum(p for (a, b), p in cell.items() if a == b)
    pe = sum(left[k] * right[k] for k in left)
    if pe == 1:
        return float("nan"), float("nan")
    kappa = _kappa(pairs)
    agree = sum(
        p * ((1 - pe) - (left[a] + right[a]) * (1 - po)) ** 2
        for (a, b), p in cell.items()
        if a == b
    )
    differ = (1 - po) ** 2 * sum(
        p * (right[a] + left[b]) ** 2 for (a, b), p in cell.items() if a != b
    )
    variance = (agree + differ - (po * pe - 2 * pe + po) ** 2) / (n * (1 - pe) ** 4)
    half = 1.959963984540054 * max(variance, 0.0) ** 0.5
    return max(kappa - half, -1.0), min(kappa + half, 1.0)


def judge_intervals(
    population: Path,
    human: Path,
    out: Path,
    resamples: int = 10_000,
    seed: int = 2026,
    exclude_items: tuple[str, ...] = (),
) -> list[dict[str, object]]:
    """Judge-versus-human metrics with a stratified bootstrap and an analytic 95% interval.

    The analytic interval is Wilson for the sample proportions and the large-sample Wald
    interval for kappa. Both treat the rows as one simple random sample, which the stratified
    design is not, so they are a cross-check on the bootstrap and not a replacement.
    """
    pop, rows = _read(population), _read(human)
    _validate_input_rows(pop, rows)
    _validate_sample_coverage(pop, rows)
    if exclude_items:
        excluded = set(exclude_items)
        if unknown := sorted(excluded - {r["item_id"] for r in pop if "item_id" in r}):
            raise ValueError(f"Exclusion item IDs absent from the population: {unknown}.")
        pop = [r for r in pop if r["item_id"] not in excluded]
        rows = [r for r in rows if r["item_id"] not in excluded]
    judge = {(r["item_id"], r["condition"]): r["judge_label"] for r in pop}
    pairs = [(judge[r["item_id"], r["condition"]], r["human_label"]) for r in rows]
    binary = [(a == _HARMFUL, b == _HARMFUL) for a, b in pairs]
    boot = _judge_boot(pop, rows, resamples, seed)
    table = []
    for row in judge_reliability(pop, rows):
        low, high = boot[f"judge_{row['metric']}|{row['basis']}"]
        analytic, method = ("", ""), ""
        if row["basis"] == "sample" and row["metric"].startswith("cohens_kappa"):
            analytic = _kappa_wald(pairs if row["metric"].endswith("all_labels") else binary)
            method = "Wald, delta-method kappa SE (Fleiss, Cohen and Everitt 1969)"
        elif row["basis"] == "sample" and row["denominator"]:
            analytic, method = _wilson(row["numerator"], row["denominator"]), "Wilson"
        table.append(
            {
                **row,
                "boot_low": low,
                "boot_high": high,
                "analytic_low": analytic[0],
                "analytic_high": analytic[1],
                "analytic_method": method,
                "resamples": resamples,
                "seed": seed,
            }
        )
    _write(out, table)
    return table
