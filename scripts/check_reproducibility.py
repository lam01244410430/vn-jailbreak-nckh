#!/usr/bin/env python3
"""Regenerate fast label-driven aggregates and byte-compare them with committed metrics.

This is a reproducibility gate for the documented Python 3.11 environment. It deliberately
excludes the expensive calibration bootstrap and never writes into ``metrics/``.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_CHECKS = {
    "analyze-labels": {
        "guard_input_miss_rates.csv",
        "guard_input_miss_vs_vi_t0.csv",
        "judge_vs_human.csv",
        "tokenizer_outcomes.csv",
        "tokenizer_outcome_correlation.csv",
    },
    "tokenizer-rho": {
        "tokenizer_rho_intervals.csv",
        "tokenizer_rho_leave_one_out.csv",
    },
}


def main() -> int:
    executable = shutil.which("vnjb")
    if executable is None:
        print("vnjb executable is not installed", file=sys.stderr)
        return 2
    mismatches: list[str] = []
    with tempfile.TemporaryDirectory(prefix="vnjb-repro-") as temporary:
        temp_root = Path(temporary)
        for command, filenames in _CHECKS.items():
            output = temp_root / command
            output.mkdir()
            result = subprocess.run(
                [executable, command, "--output", str(output)],
                cwd=ROOT,
                check=False,
                capture_output=True,
                text=True,
            )
            if result.returncode:
                print(result.stdout, end="")
                print(result.stderr, end="", file=sys.stderr)
                print(f"{command} failed with exit code {result.returncode}", file=sys.stderr)
                return result.returncode
            for filename in sorted(filenames):
                generated = output / filename
                committed = ROOT / "metrics" / filename
                if not generated.is_file():
                    mismatches.append(f"{filename}: missing regenerated file")
                elif generated.read_bytes() != committed.read_bytes():
                    mismatches.append(f"{filename}: differs from committed metrics")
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
    print(f"{sum(map(len, _CHECKS.values()))} aggregate files match committed metrics")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
