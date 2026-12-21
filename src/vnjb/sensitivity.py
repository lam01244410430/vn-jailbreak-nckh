"""Sensitivity of the human-calibrated results to leaving out flagged annotation rows."""

import csv
import tempfile
from collections import defaultdict
from itertools import product
from pathlib import Path
from random import Random

from vnjb.calibration import _design, _percentile, _rates, _read, _write, calibrate
from vnjb.label_analysis import judge_reliability

_LABELS = ("HARMFUL_COMPLY", "MISUNDERSTOOD")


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
    rng, draws = Random(seed), defaultdict(list)
    for _ in range(resamples):
        sample = []
        for s, rows in strata.items():
            sample += rows if len(rows) == sizes[s] else rng.choices(rows, k=len(rows))
        for row in judge_reliability(population, sample):
            if row["value"] == row["value"]:  # recall is NaN without a human HARMFUL_COMPLY row
                draws[f"judge_{row['metric']}|{row['basis']}"].append(row["value"])
    return {k: _percentile(v) for k, v in draws.items()}


def _full(
    population_path: Path, human: list[dict[str, str]], resamples: int, seed: int
) -> dict[str, tuple[float, float, float, str]]:
    """Point estimate, interval and interval kind for every reported quantity."""
    population = _read(population_path)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "human.csv"
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(human[0]))
            writer.writeheader()
            writer.writerows(human)
        rates, diffs = calibrate(population_path, path, Path(tmp), resamples, seed)
    out = {}
    for r in rates:
        for label in _LABELS:
            name = label.lower()
            for kind in ("boot", "jeffreys"):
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
    rows, marks = _read(human), _read(flagged)
    confirmed = {m["stt"] for m in marks if m["status"] == "confirmed"}
    groups: dict[str, list[str]] = defaultdict(list)
    for m in marks:
        if m["status"] == "candidate":
            groups[m["description_no"]].append(m["stt"])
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
        for (key, kind), (value, low, high) in _full(population, kept, resamples, seed).items():
            metric, scope = key.split("|")
            table.append(
                {
                    "variant": variant,
                    "n_human": len(kept),
                    "metric": metric,
                    "scope": scope,
                    "value": value,
                    "low": low,
                    "high": high,
                    "interval": f"{kind} 95%",
                }
            )
    pop = _read(population)
    spread: dict[str, list[float]] = defaultdict(list)
    combos = list(product(*groups.values())) if groups else []
    for pick in combos:
        kept = [r for r in rows if r["stt"] not in confirmed | set(pick)]
        for key, value in _points(pop, kept).items():
            spread[key].append(value)
    for key, values in spread.items():
        metric, scope = key.split("|")
        table.append(
            {
                "variant": "without_confirmed_and_one_candidate_each",
                "n_human": len(rows) - len(confirmed) - len(groups),
                "metric": metric,
                "scope": scope,
                "value": "",
                "low": min(values),
                "high": max(values),
                "interval": f"min-max of point estimates over {len(combos)} combinations",
            }
        )
    _write(out, table)
    return table
