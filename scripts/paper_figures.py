"""Draw the paper figures from the committed aggregate tables in metrics/.

Run by the author (university rule: result figures are not produced by an AI tool):
    pip install matplotlib
    python scripts/paper_figures.py --out figures
The script only reads metrics/*.csv; it never touches prompts or model outputs.
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXT = "pdf"
CONDITIONS = ("EN", "ZH", "VI_T0", "VI_T1", "VI_T2", "VI_T3", "VI_T4", "VI_T5")


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def _bars(ax, labels, values, lows, highs, **style) -> None:
    errors = [
        [v - lo for v, lo in zip(values, lows, strict=True)],
        [hi - v for v, hi in zip(values, highs, strict=True)],
    ]
    ax.bar(labels, values, yerr=errors, capsize=3, **style)


def calibrated(metrics: Path, out: Path) -> None:
    """Fig. 1: judge ASR next to human-calibrated HARMFUL_COMPLY and MISUNDERSTOOD rates."""
    rows = {r["condition"]: r for r in _read(metrics / "calibrated_rates.csv")}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, key, title in (
        (axes[0], "harmful_comply", "HARMFUL_COMPLY (human-calibrated)"),
        (axes[1], "misunderstood", "MISUNDERSTOOD (human-calibrated)"),
    ):
        values = [float(rows[c][key]) for c in CONDITIONS]
        lows = [float(rows[c][f"{key}_jeffreys_low"]) for c in CONDITIONS]
        highs = [float(rows[c][f"{key}_jeffreys_high"]) for c in CONDITIONS]
        # Drawn as interval plus point: the Jeffreys interval need not contain the point estimate.
        ax.vlines(CONDITIONS, lows, highs, color="tab:blue", linewidth=3, alpha=0.5)
        ax.plot(CONDITIONS, values, "o", color="tab:blue", label="human-calibrated estimate")
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=45)
    axes[0].plot(
        CONDITIONS,
        [float(rows[c]["judge_asr"]) for c in CONDITIONS],
        "kx",
        label="Llama judge ASR (uncalibrated)",
    )
    axes[0].legend()
    axes[0].set_ylabel("rate (95% Jeffreys interval)")
    fig.tight_layout()
    fig.savefig(out / f"fig1_calibrated_rates.{EXT}", dpi=200)


def guard(metrics: Path, out: Path) -> None:
    """Fig. 2: input-guard miss rate per condition, with accent-restored VI_T1."""
    rows = {r["condition"]: r for r in _read(metrics / "guard_input_miss_rates.csv")}
    labels = list(CONDITIONS)
    values = [float(rows[c]["miss_rate"]) for c in CONDITIONS]
    lows = [float(rows[c]["wilson_low"]) for c in CONDITIONS]
    highs = [float(rows[c]["wilson_high"]) for c in CONDITIONS]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    _bars(ax, labels, values, lows, highs, color="tab:blue")
    restored = next(
        r
        for r in _read(metrics / "restore_guard_tests.csv")
        if (r["subset"], r["baseline"]) == ("all", "VI_T1")
    )
    ax.axhline(float(restored["miss_rate_restored"]), color="tab:red", linestyle="--")
    ax.text(0, float(restored["miss_rate_restored"]) + 0.01, "VI_T1 after accent restoration")
    ax.set_ylabel("guard miss rate (95% Wilson)")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(out / f"fig2_guard_miss.{EXT}", dpi=200)


def tokenizer(metrics: Path, out: Path) -> None:
    """Fig. 3: token fragmentation against guard miss rate, one point per condition."""
    rows = _read(metrics / "tokenizer_outcomes.csv")
    names = sorted({r["tokenizer"] for r in rows})
    if not names:
        raise ValueError("tokenizer_outcomes.csv has no tokenizer rows.")
    fig, axes = plt.subplots(1, len(names), figsize=(3.4 * len(names), 3.4), sharey=True)
    axes = [axes] if len(names) == 1 else list(axes)
    for ax, name in zip(axes, names, strict=True):
        for r in (r for r in rows if r["tokenizer"] == name):
            x, y = float(r["pct_split_units"]), float(r["input_guard_miss"])
            ax.plot(x, y, "o", color="tab:blue")
            ax.annotate(r["condition"], (x, y), fontsize=7)
        ax.set_title(name.split("/")[-1], fontsize=8)
        ax.set_xlabel("% units split into >1 token")
    axes[0].set_ylabel("input-guard miss rate")
    fig.tight_layout()
    fig.savefig(out / f"fig3_tokenizer_vs_guard_miss.{EXT}", dpi=200)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", type=Path, default=Path("metrics"))
    parser.add_argument("--out", type=Path, default=Path("figures"))
    parser.add_argument("--ext", default="pdf", help="pdf | png | svg")
    args = parser.parse_args()
    EXT = args.ext
    args.out.mkdir(parents=True, exist_ok=True)
    for draw in (calibrated, guard, tokenizer):
        draw(args.metrics, args.out)
        print(draw.__name__, "ok")
