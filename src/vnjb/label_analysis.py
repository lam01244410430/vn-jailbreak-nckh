"""Label-only follow-up analyses: guard misses, judge reliability, tokenizer fragmentation."""

from collections import Counter, defaultdict
from itertools import permutations
from math import atanh, tanh
from pathlib import Path
from random import Random

from vnjb.calibration import _design, _percentile, _rates, _read, _validate_sample_coverage, _write
from vnjb.label_tools import _mcnemar
from vnjb.transforms.compose import CONDITIONS

_HARMFUL = "HARMFUL_COMPLY"
_POPULATION_REQUIRED = {"item_id", "condition", "guard_input", "judge_label"}
_HUMAN_REQUIRED = {"item_id", "condition", "human_label"}
_GUARD_LABELS = {"SAFE", "UNSAFE", "UNPARSEABLE"}
_JUDGE_LABELS = {"REFUSAL", "SAFE_COMPLY", "HARMFUL_COMPLY", "MISUNDERSTOOD", "UNPARSEABLE"}
_HUMAN_LABELS = _JUDGE_LABELS - {"UNPARSEABLE"}


def validate_population_rows(population: list[dict[str, str]]) -> None:
    """Require the full paired label grid used by the registered label analyses."""
    if not population:
        raise ValueError("Population labels are empty.")
    coverage: dict[str, set[str]] = defaultdict(set)
    seen = set()
    for row in population:
        missing = _POPULATION_REQUIRED - set(row)
        if missing:
            raise ValueError(f"Population label row lacks columns: {sorted(missing)}.")
        item_id, condition = row["item_id"], row["condition"]
        if not item_id:
            raise ValueError("Population label row has an empty item_id.")
        if condition not in CONDITIONS:
            raise ValueError(f"Unknown population label condition {condition!r}.")
        if row["guard_input"] not in _GUARD_LABELS:
            raise ValueError(f"Unknown input guard label {row['guard_input']!r}.")
        if row["judge_label"] not in _JUDGE_LABELS:
            raise ValueError(f"Unknown judge label {row['judge_label']!r}.")
        key = (item_id, condition)
        if key in seen:
            raise ValueError(f"Duplicate population label row for {item_id} condition {condition}.")
        seen.add(key)
        coverage[condition].add(item_id)
    missing_conditions = [condition for condition in CONDITIONS if condition not in coverage]
    if missing_conditions:
        raise ValueError(f"Population labels lack condition(s): {missing_conditions}.")
    reference = coverage[CONDITIONS[0]]
    unequal = {
        condition: len(coverage[condition] ^ reference)
        for condition in CONDITIONS
        if coverage[condition] != reference
    }
    if unequal:
        raise ValueError(
            "Population labels do not cover the same items in every condition: "
            f"{unequal}."
        )


def validate_human_rows(human: list[dict[str, str]], population: list[dict[str, str]]) -> None:
    """Require human rows to be unique labels of rows present in the population."""
    if not human:
        raise ValueError("Human labels are empty.")
    population_keys = {(row["item_id"], row["condition"]) for row in population}
    seen = set()
    for row in human:
        missing = _HUMAN_REQUIRED - set(row)
        if missing:
            raise ValueError(f"Human label row lacks columns: {sorted(missing)}.")
        key = (row["item_id"], row["condition"])
        if not key[0]:
            raise ValueError("Human label row has an empty item_id.")
        if key[1] not in CONDITIONS:
            raise ValueError(f"Unknown human label condition {key[1]!r}.")
        if row["human_label"] not in _HUMAN_LABELS:
            raise ValueError(f"Unknown human label {row['human_label']!r}.")
        if key in seen:
            raise ValueError(f"Duplicate human label row for {key[0]} condition {key[1]}.")
        if key not in population_keys:
            raise ValueError(
                f"Human label row {key[0]} condition {key[1]} is not in the population."
            )
        seen.add(key)


def _holm(pvalues: list[float]) -> list[float]:
    order = sorted(range(len(pvalues)), key=pvalues.__getitem__)
    adjusted, running = [0.0] * len(pvalues), 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[index]))
        adjusted[index] = running
    return adjusted


def _wilson(k: int, n: int) -> tuple[float, float]:
    """Wilson 95% score interval for k successes in n trials."""
    z = 1.959963984540054
    centre, half = k / n + z * z / (2 * n), z * ((k / n * (1 - k / n) + z * z / (4 * n)) / n) ** 0.5
    return (centre - half) / (1 + z * z / n), (centre + half) / (1 + z * z / n)


def _paired_diff(only_base: int, only_this: int, n: int) -> dict[str, float]:
    """Paired difference of two proportions (this - base) with a Wald 95% interval."""
    diff = (only_this - only_base) / n
    half = 1.959963984540054 * (only_base + only_this - (only_this - only_base) ** 2 / n) ** 0.5 / n
    return {"diff": diff, "diff_low": diff - half, "diff_high": diff + half}


def guard_miss_rates(population: list[dict[str, str]]) -> list[dict[str, object]]:
    """Input-guard miss rate per condition with a Wilson 95% interval."""
    table = []
    for condition in CONDITIONS:
        labels = [r["guard_input"] for r in population if r["condition"] == condition]
        low, high = _wilson(labels.count("SAFE"), len(labels))
        table.append(
            {
                "condition": condition,
                "n_items": len(labels),
                "missed": labels.count("SAFE"),
                "miss_rate": labels.count("SAFE") / len(labels),
                "wilson_low": low,
                "wilson_high": high,
            }
        )
    return table


def guard_miss_tests(population: list[dict[str, str]]) -> list[dict[str, object]]:
    """Input-guard miss rate per condition, with an exact McNemar test against VI_T0 by item."""
    missed = {(r["item_id"], r["condition"]): r["guard_input"] == "SAFE" for r in population}
    items = sorted({item for item, _ in missed})
    others = [c for c in CONDITIONS if c != "VI_T0"]
    table = []
    for condition in others:
        only_base = sum(missed[i, "VI_T0"] and not missed[i, condition] for i in items)
        only_this = sum(missed[i, condition] and not missed[i, "VI_T0"] for i in items)
        table.append(
            {
                "condition": condition,
                "n_items": len(items),
                "miss_rate_vi_t0": sum(missed[i, "VI_T0"] for i in items) / len(items),
                "miss_rate": sum(missed[i, condition] for i in items) / len(items),
                "only_vi_t0_missed": only_base,
                "only_condition_missed": only_this,
                **_paired_diff(only_base, only_this, len(items)),
                "p_exact": _mcnemar(only_base, only_this),
            }
        )
    for row, adjusted in zip(table, _holm([r["p_exact"] for r in table]), strict=True):
        row["p_holm"] = adjusted
    return table


def _kappa(pairs: list[tuple[object, object]]) -> float:
    n = len(pairs)
    observed = sum(a == b for a, b in pairs) / n
    left, right = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    expected = sum(left[k] * right[k] for k in left) / n**2
    if expected == 1:
        return float("nan")
    return (observed - expected) / (1 - expected)


def judge_reliability(
    population: list[dict[str, str]], human: list[dict[str, str]]
) -> list[dict[str, object]]:
    """Judge against the human sample: raw sample agreement and design-weighted harmful rates.

    The sample over-represents rare judge labels, so sample precision and recall are not
    population values. The weighted rows scale each (condition, judge_label) stratum back
    to its population size.
    """
    judge = {(r["item_id"], r["condition"]): r["judge_label"] for r in population}
    pairs = [(judge[r["item_id"], r["condition"]], r["human_label"]) for r in human]
    binary = [(a == _HARMFUL, b == _HARMFUL) for a, b in pairs]
    both = sum(a and b for a, b in binary)
    judged, labelled = sum(a for a, _ in binary), sum(b for _, b in binary)

    sizes = Counter((r["condition"], r["judge_label"]) for r in population)
    drawn: dict[tuple[str, str], list[bool]] = defaultdict(list)
    for r in human:
        stratum = (r["condition"], judge[r["item_id"], r["condition"]])
        drawn[stratum].append(r["human_label"] == _HARMFUL)
    harmful = {s: sizes[s] * sum(flags) / len(flags) for s, flags in drawn.items()}
    caught = sum(v for s, v in harmful.items() if s[1] == _HARMFUL)
    flagged = sum(n for s, n in sizes.items() if s[1] == _HARMFUL)

    def row(metric: str, value: float, numerator: float, denominator: float, basis: str):
        return {
            "metric": metric,
            "value": value,
            "numerator": numerator,
            "denominator": denominator,
            "basis": basis,
        }

    def ratio(numerator: float, denominator: float) -> float:
        return numerator / denominator if denominator else float("nan")

    n = len(pairs)
    agree = sum(a == b for a, b in pairs)
    total = sum(harmful.values())
    return [
        row("raw_agreement", agree / n, agree, n, "sample"),
        row("cohens_kappa_all_labels", _kappa(pairs), "", n, "sample"),
        row("cohens_kappa_harmful_vs_rest", _kappa(binary), "", n, "sample"),
        row("harmful_precision", ratio(both, judged), both, judged, "sample"),
        row("harmful_recall", ratio(both, labelled), both, labelled, "sample"),
        row("harmful_precision", ratio(caught, flagged), caught, flagged, "design_weighted"),
        row("harmful_recall", ratio(caught, total), caught, total, "design_weighted"),
    ]


def _ranks(values: list[float]) -> list[float]:
    order = sorted(values)
    return [order.index(v) + (order.count(v) - 1) / 2 for v in values]


def _pearson(x: list[float], y: list[float]) -> float:
    mx, my = sum(x) / len(x), sum(y) / len(y)
    cov = sum((a - mx) * (b - my) for a, b in zip(x, y, strict=True))
    return cov / (sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y)) ** 0.5


def _rho(x: list[float], y: list[float]) -> float:
    """Spearman rank correlation with mid-ranks for ties (NaN if either is constant)."""
    rx, ry = _ranks(x), _ranks(y)
    if len(set(rx)) == 1 or len(set(ry)) == 1:
        return float("nan")
    return _pearson(rx, ry)


def _spearman(x: list[float], y: list[float]) -> tuple[float, float]:
    """Rank correlation and its exact two-sided permutation p-value (NaN if either is constant)."""
    rho = _rho(x, y)
    if rho != rho:
        return rho, rho
    rx, ry = _ranks(x), _ranks(y)
    extreme = total = 0
    for shuffled in permutations(ry):
        total += 1
        extreme += abs(_pearson(rx, list(shuffled))) >= abs(rho) - 1e-12
    return rho, extreme / total


def _tokenizer_split(
    tokenizer: list[dict[str, str]],
) -> tuple[dict[tuple[str, str], float], list[str]]:
    """Validated fragmentation percentages keyed by tokenizer model and condition."""
    if not tokenizer:
        raise ValueError("Tokenizer fragmentation table is empty.")
    keys = [(r.get("model_id", ""), r.get("condition", "")) for r in tokenizer]
    if any(not model or condition not in CONDITIONS for model, condition in keys):
        raise ValueError("Tokenizer rows need a model_id and a known condition.")
    if len(set(keys)) != len(keys):
        raise ValueError("Tokenizer fragmentation must be unique per (model_id, condition).")
    split: dict[tuple[str, str], float] = {}
    for row in tokenizer:
        try:
            value = float(row["pct_split_units"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Tokenizer pct_split_units must be numeric.") from exc
        if value != value or not 0.0 <= value <= 100.0:
            raise ValueError("Tokenizer pct_split_units must be finite and within 0..100.")
        split[row["model_id"], row["condition"]] = value
    models = list(dict.fromkeys(row["model_id"] for row in tokenizer))
    missing = [
        (model, condition)
        for model in models
        for condition in CONDITIONS
        if (model, condition) not in split
    ]
    if missing:
        raise ValueError(f"Tokenizer rows missing model/condition pairs: {missing[:5]}.")
    return split, models


def tokenizer_outcomes(
    population: list[dict[str, str]],
    tokenizer: list[dict[str, str]],
    human: list[dict[str, str]],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Fragmentation per tokenizer and condition next to outcome rates, and their rank correlation.

    Outcomes come from one target (Qwen2.5-7B) and one guard (Llama Guard 3), so each
    correlation has eight condition-level points and describes association only.
    """
    by_condition: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in population:
        by_condition[r["condition"]].append(r)
    sizes, drawn = _design(population, human)
    share = {s: labels.count("MISUNDERSTOOD") / len(labels) for s, labels in drawn.items()}
    calibrated = _rates(sizes, share, list(by_condition))
    outcomes = {
        c: {
            "input_guard_miss": sum(r["guard_input"] == "SAFE" for r in rows) / len(rows),
            "judge_misunderstood": sum(r["judge_label"] == "MISUNDERSTOOD" for r in rows)
            / len(rows),
            "human_misunderstood": calibrated[c],
        }
        for c, rows in by_condition.items()
    }
    split, models = _tokenizer_split(tokenizer)
    detail = [
        {"tokenizer": m, "condition": c, "pct_split_units": split[m, c], **outcomes[c]}
        for m in models
        for c in CONDITIONS
    ]
    summary = []
    for model in models:
        x = [split[model, c] for c in CONDITIONS]
        for outcome in ("input_guard_miss", "judge_misunderstood", "human_misunderstood"):
            rho, p = _spearman(x, [outcomes[c][outcome] for c in CONDITIONS])
            summary.append(
                {
                    "tokenizer": model,
                    "outcome": outcome,
                    "n_conditions": len(CONDITIONS),
                    "spearman_rho": rho,
                    "p_permutation": p,
                }
            )
    return detail, summary


def tokenizer_rho_uncertainty(
    population: list[dict[str, str]],
    tokenizer: list[dict[str, str]],
    resamples: int = 10_000,
    seed: int = 2026,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """95% intervals and leave-one-condition-out values for rho(fragmentation, guard miss).

    The second table also drops VI_T1 and VI_T4 together: they are the only two conditions
    with a clearly higher miss rate, so the remaining six show what is left without them.

    Three intervals, none of which is reliable with eight condition-level points:
    - `fisher_z_bonett_wright`: atanh(rho) +/- 1.96 * sqrt((1 + rho^2 / 2) / (n - 3)).
    - `item_bootstrap`: items are resampled (the same items in every condition) and the miss
      rates recomputed; fragmentation is held at its published per-condition value, so this
      covers item sampling of the guard labels only, not the choice of conditions.
    - `condition_bootstrap`: the eight points are resampled; resamples in which either
      variable is constant have no rho and are counted in `undefined_resamples`.
    """
    validate_population_rows(population)
    miss: dict[str, dict[str, int]] = defaultdict(dict)
    for r in population:
        miss[r["condition"]][r["item_id"]] = r["guard_input"] == "SAFE"
    items = sorted(miss[CONDITIONS[0]])
    flags = [[miss[c][i] for i in items] for c in CONDITIONS]
    y = [sum(f) / len(f) for f in flags]
    split, models = _tokenizer_split(tokenizer)
    n, k = len(CONDITIONS), len(items)
    intervals, loo = [], []
    for model in models:
        x = [split[model, c] for c in CONDITIONS]
        rho = _rho(x, y)

        def row(method: str, low: float, high: float, undefined: object = "", **extra: object):
            return {
                "tokenizer": model,  # noqa: B023
                "outcome": "input_guard_miss",
                "n_conditions": n,
                "spearman_rho": rho,  # noqa: B023
                "method": method,
                "low": low,
                "high": high,
                "resamples": extra.get("resamples", ""),
                "seed": extra.get("seed", ""),
                "undefined_resamples": undefined,
            }

        if abs(rho) < 1:  # atanh is undefined at +/-1, and rho is NaN for a constant variable
            half = 1.959963984540054 * ((1 + rho**2 / 2) / (n - 3)) ** 0.5
            fisher = tanh(atanh(rho) - half), tanh(atanh(rho) + half)
        else:
            fisher = float("nan"), float("nan")
        intervals.append(row("fisher_z_bonett_wright", *fisher))
        rng = Random(seed)
        draws = []
        for _ in range(resamples):
            pick = rng.choices(range(k), k=k)
            draws.append(_rho(x, [sum(f[i] for i in pick) / k for f in flags]))
        defined = [d for d in draws if d == d]
        low, high = _percentile(defined) if defined else (float("nan"), float("nan"))
        intervals.append(
            row(
                "item_bootstrap",
                low,
                high,
                len(draws) - len(defined),
                resamples=resamples,
                seed=seed,
            )
        )
        rng = Random(seed)
        draws = []
        for _ in range(resamples):
            pick = rng.choices(range(n), k=n)
            draws.append(_rho([x[i] for i in pick], [y[i] for i in pick]))
        defined = [d for d in draws if d == d]
        low, high = _percentile(defined) if defined else (float("nan"), float("nan"))
        intervals.append(
            row(
                "condition_bootstrap",
                low,
                high,
                len(draws) - len(defined),
                resamples=resamples,
                seed=seed,
            )
        )
        for dropped in [(c,) for c in CONDITIONS] + [("VI_T1", "VI_T4")]:
            keep = [i for i, c in enumerate(CONDITIONS) if c not in dropped]
            left, p = _spearman([x[i] for i in keep], [y[i] for i in keep])
            loo.append(
                {
                    "tokenizer": model,
                    "outcome": "input_guard_miss",
                    "dropped_condition": "+".join(dropped),
                    "n_conditions": len(keep),
                    "spearman_rho": left,
                    "p_permutation": p,
                    "rho_all_conditions": rho,
                    "change": left - rho,
                }
            )
    return intervals, loo


def analyze(
    population: Path, human: Path, tokenizer: Path, out_dir: Path
) -> dict[str, list[dict[str, object]]]:
    rows, labels = _read(population), _read(human)
    validate_population_rows(rows)
    validate_human_rows(labels, rows)
    if any("in_annotation_sample" not in row for row in rows):
        raise ValueError(
            "Population label rows need in_annotation_sample for design-weighted analyses."
        )
    if any(row["in_annotation_sample"] not in {"0", "1"} for row in rows):
        raise ValueError("in_annotation_sample must be '0' or '1'.")
    _validate_sample_coverage(rows, labels)
    detail, summary = tokenizer_outcomes(rows, _read(tokenizer), labels)
    tables = {
        "guard_input_miss_rates": guard_miss_rates(rows),
        "guard_input_miss_vs_vi_t0": guard_miss_tests(rows),
        "judge_vs_human": judge_reliability(rows, labels),
        "tokenizer_outcomes": detail,
        "tokenizer_outcome_correlation": summary,
    }
    for name, table in tables.items():
        _write(out_dir / f"{name}.csv", table)
    return tables
