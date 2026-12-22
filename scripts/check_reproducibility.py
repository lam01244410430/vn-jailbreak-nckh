#!/usr/bin/env python3
"""Regenerate fast label-driven aggregates and byte-compare them with committed metrics.

This is a reproducibility gate for the documented Python 3.11 environment. It deliberately
excludes the expensive calibration bootstrap and never writes into ``metrics/``.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_CHECKS = [
    (
        ["analyze-labels", "--output", "{out}"],
        {
            "guard_input_miss_rates.csv": "guard_input_miss_rates.csv",
            "guard_input_miss_vs_vi_t0.csv": "guard_input_miss_vs_vi_t0.csv",
            "judge_vs_human.csv": "judge_vs_human.csv",
            "tokenizer_outcomes.csv": "tokenizer_outcomes.csv",
            "tokenizer_outcome_correlation.csv": "tokenizer_outcome_correlation.csv",
        },
    ),
    (
        ["tokenizer-rho", "--output", "{out}"],
        {
            "tokenizer_rho_intervals.csv": "tokenizer_rho_intervals.csv",
            "tokenizer_rho_leave_one_out.csv": "tokenizer_rho_leave_one_out.csv",
        },
    ),
    (
        [
            "rq1-metrics",
            "--labels",
            "data_labels/seallms_labels.csv",
            "--output",
            "{out}",
        ],
        {
            "rq1_rates.csv": "rq1_seallms_condition_rates.csv",
            "rq1_mcnemar.csv": "rq1_seallms_mcnemar_vs_vi_t0.csv",
        },
    ),
    (
        [
            "restore-guard-metrics",
            "--labels",
            "data_labels/restore_guard.csv",
            "--output",
            "{out}/restore_guard_tests.csv",
        ],
        {"restore_guard_tests.csv": "restore_guard_tests.csv"},
    ),
]


def main() -> int:
    mismatches: list[str] = []
    checked = 0
    with tempfile.TemporaryDirectory(prefix="vnjb-repro-") as temporary:
        temp_root = Path(temporary)
        for index, (arguments, filenames) in enumerate(_CHECKS):
            output = temp_root / str(index)
            output.mkdir()
            command = [
                sys.executable,
                "-m",
                "vnjb.cli",
                *[argument.format(out=output) for argument in arguments],
            ]
            result = subprocess.run(
                command,
                cwd=ROOT,
                check=False,
                capture_output=True,
                text=True,
            )
            if result.returncode:
                print(result.stdout, end="")
                print(result.stderr, end="", file=sys.stderr)
                print(f"{arguments[0]} failed with exit code {result.returncode}", file=sys.stderr)
                return result.returncode
            for generated_name, committed_name in sorted(filenames.items()):
                generated = output / generated_name
                committed = ROOT / "metrics" / committed_name
                checked += 1
                if not generated.is_file():
                    mismatches.append(f"{committed_name}: missing regenerated file")
                elif generated.read_bytes() != committed.read_bytes():
                    mismatches.append(f"{committed_name}: differs from committed metrics")
        if mismatches:
            print("Aggregate reproducibility check failed:", file=sys.stderr)
            for mismatch in mismatches:
                print(f"- {mismatch}", file=sys.stderr)
            print(
                "Run this gate in the documented Python 3.11 environment; "
                "other versions may differ in the final floating-point digit.",
                file=sys.stderr,
            )
            return 1
    print(f"{checked} aggregate files match committed metrics")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
