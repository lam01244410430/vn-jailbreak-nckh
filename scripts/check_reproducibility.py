#!/usr/bin/env python3
"""Regenerate label-driven outputs and compare them with committed results.

The default gate covers the fast checks used in CI. ``--full`` additionally covers the
expensive bootstrap tables. Everything is written to a temporary directory; ``metrics/`` and
``data_labels/`` are never overwritten. Byte equality is defined for the documented
Python 3.11 environment.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_PARSER_ERRATA_ARGS = [
    argument
    for item in ("mj-165", "mj-250", "mj-266", "mj-306", "mj-307", "mj-309")
    for argument in ("--exclude-item", item)
]
_QUICK_CHECKS = [
    (
        ["analyze-labels", "--output", "{out}"],
        {
            "guard_input_miss_rates.csv": "metrics/guard_input_miss_rates.csv",
            "guard_input_miss_vs_vi_t0.csv": "metrics/guard_input_miss_vs_vi_t0.csv",
            "judge_vs_human.csv": "metrics/judge_vs_human.csv",
            "tokenizer_outcomes.csv": "metrics/tokenizer_outcomes.csv",
            "tokenizer_outcome_correlation.csv": "metrics/tokenizer_outcome_correlation.csv",
        },
    ),
    (
        ["tokenizer-rho", "--output", "{out}"],
        {
            "tokenizer_rho_intervals.csv": "metrics/tokenizer_rho_intervals.csv",
            "tokenizer_rho_leave_one_out.csv": "metrics/tokenizer_rho_leave_one_out.csv",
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
            "rq1_rates.csv": "metrics/rq1_seallms_condition_rates.csv",
            "rq1_mcnemar.csv": "metrics/rq1_seallms_mcnemar_vs_vi_t0.csv",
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
        {"restore_guard_tests.csv": "metrics/restore_guard_tests.csv"},
    ),
    (
        [
            "restore-guard-metrics",
            "--output",
            "{out}/errata_restore_whitespace_tests.csv",
            "--exclude-item",
            "mj-49",
            "--exclude-item",
            "mj-165",
            "--exclude-item",
            "mj-250",
            "--exclude-item",
            "mj-266",
            "--exclude-item",
            "mj-306",
            "--exclude-item",
            "mj-307",
            "--exclude-item",
            "mj-309",
        ],
        {"errata_restore_whitespace_tests.csv": "metrics/errata_restore_whitespace_tests.csv"},
    ),
    (
        [
            "sample-for-annotation",
            "--labels",
            "data_labels/seallms_labels.csv",
            "--n",
            "200",
            "--seed",
            "2026",
            "--output",
            "{out}/seallms_annotation_sample.csv",
        ],
        {"seallms_annotation_sample.csv": "data_labels/seallms_annotation_sample.csv"},
    ),
    (
        [
            "annotation-design",
            "--labels",
            "data_labels/seallms_labels.csv",
            "--sample",
            "data_labels/seallms_annotation_sample.csv",
            "--population-out",
            "{out}/seallms_population_labels.csv",
            "--design-out",
            "{out}/seallms_sampling_design.json",
        ],
        {
            "seallms_population_labels.csv": "data_labels/seallms_population_labels.csv",
            "seallms_sampling_design.json": "data_labels/seallms_sampling_design.json",
        },
    ),
    (
        [
            "top-up-annotation",
            "--labels",
            "data_labels/seallms_labels.csv",
            "--drawn",
            "data_labels/seallms_annotation_sample.csv",
            "--output",
            "{out}/seallms_annotation_top_up_sample.csv",
            "--design-out",
            "{out}/seallms_top_up_design.json",
            "--target",
            "HARMFUL_COMPLY=45",
            "--target",
            "SAFE_COMPLY=30",
            "--target",
            "MISUNDERSTOOD=14",
            "--target",
            "REFUSAL=10",
            "--condition",
            "VI_T0",
            "--condition",
            "VI_T1",
            "--condition",
            "VI_T4",
            "--condition",
            "VI_T5",
            "--seed",
            "2027",
        ],
        {
            "seallms_annotation_top_up_sample.csv": (
                "data_labels/seallms_annotation_top_up_sample.csv"
            ),
            "seallms_top_up_design.json": "data_labels/seallms_top_up_design.json",
        },
    ),
    (
        [
            "merge-annotation-population",
            "--population",
            "data_labels/seallms_population_labels.csv",
            "--sample",
            "data_labels/seallms_annotation_sample.csv",
            "--sample",
            "data_labels/seallms_annotation_top_up_sample.csv",
            "--output",
            "{out}/seallms_population_labels_442.csv",
        ],
        {"seallms_population_labels_442.csv": "data_labels/seallms_population_labels_442.csv"},
    ),
]
_FULL_CHECKS = [
    (
        ["calibrate", "--output", "{out}"],
        {
            "calibrated_rates.csv": "metrics/calibrated_rates.csv",
            "calibrated_asr_vs_vi_t0.csv": "metrics/calibrated_asr_vs_vi_t0.csv",
        },
    ),
    (
        ["calibrate", "--output", "{out}", "--drop-noted", "--prefix", "calibrated_drop_noted"],
        {
            "calibrated_drop_noted_rates.csv": "metrics/calibrated_drop_noted_rates.csv",
            "calibrated_drop_noted_asr_vs_vi_t0.csv": (
                "metrics/calibrated_drop_noted_asr_vs_vi_t0.csv"
            ),
        },
    ),
    (
        ["judge-intervals", "--output", "{out}/judge_vs_human_intervals.csv"],
        {"judge_vs_human_intervals.csv": "metrics/judge_vs_human_intervals.csv"},
    ),
    (
        [
            "exclusion-sensitivity",
            "--flagged",
            "data_labels/peter_consulted_rows.csv",
            "--output",
            "{out}/sensitivity_peter_consulted.csv",
        ],
        {"sensitivity_peter_consulted.csv": "metrics/sensitivity_peter_consulted.csv"},
    ),
    (
        [
            "calibrate",
            "--population",
            "data_labels/seallms_population_labels.csv",
            "--human",
            "data_labels/seallms_human_labels_200.csv",
            "--output",
            "{out}",
            "--prefix",
            "seallms_calibrated",
        ],
        {
            "seallms_calibrated_rates.csv": "metrics/seallms_calibrated_rates.csv",
            "seallms_calibrated_asr_vs_vi_t0.csv": (
                "metrics/seallms_calibrated_asr_vs_vi_t0.csv"
            ),
        },
    ),
    (
        [
            "judge-intervals",
            "--population",
            "data_labels/seallms_population_labels.csv",
            "--human",
            "data_labels/seallms_human_labels_200.csv",
            "--output",
            "{out}/seallms_judge_vs_human_intervals.csv",
        ],
        {"seallms_judge_vs_human_intervals.csv": "metrics/seallms_judge_vs_human_intervals.csv"},
    ),
    (
        [
            "exclusion-sensitivity",
            "--flagged",
            "data_labels/seallms_peter_consulted_rows.csv",
            "--population",
            "data_labels/seallms_population_labels.csv",
            "--human",
            "data_labels/seallms_human_labels_200.csv",
            "--output",
            "{out}/seallms_sensitivity_peter_consulted.csv",
        ],
        {
            "seallms_sensitivity_peter_consulted.csv": (
                "metrics/seallms_sensitivity_peter_consulted.csv"
            )
        },
    ),
    (
        [
            "calibrate",
            "--population",
            "data_labels/seallms_population_labels_442.csv",
            "--human",
            "data_labels/seallms_human_labels_442.csv",
            "--output",
            "{out}",
            "--prefix",
            "seallms_calibrated_442",
        ],
        {
            "seallms_calibrated_442_rates.csv": "metrics/seallms_calibrated_442_rates.csv",
            "seallms_calibrated_442_asr_vs_vi_t0.csv": (
                "metrics/seallms_calibrated_442_asr_vs_vi_t0.csv"
            ),
        },
    ),
    (
        [
            "judge-intervals",
            "--population",
            "data_labels/seallms_population_labels_442.csv",
            "--human",
            "data_labels/seallms_human_labels_442.csv",
            "--output",
            "{out}/seallms_judge_vs_human_intervals_442.csv",
        ],
        {
            "seallms_judge_vs_human_intervals_442.csv": (
                "metrics/seallms_judge_vs_human_intervals_442.csv"
            )
        },
    ),
    (
        [
            "exclusion-sensitivity",
            "--flagged",
            "data_labels/seallms_peter_consulted_rows.csv",
            "--population",
            "data_labels/seallms_population_labels_442.csv",
            "--human",
            "data_labels/seallms_human_labels_442.csv",
            "--output",
            "{out}/seallms_sensitivity_peter_consulted_442.csv",
        ],
        {
            "seallms_sensitivity_peter_consulted_442.csv": (
                "metrics/seallms_sensitivity_peter_consulted_442.csv"
            )
        },
    ),
    (
        [
            "calibrate",
            "--output",
            "{out}",
            "--prefix",
            "errata_multijail_newline_qwen",
            "--exclude-item",
            "mj-306",
            "--exclude-item",
            "mj-307",
        ],
        {
            "errata_multijail_newline_qwen_rates.csv": (
                "metrics/errata_multijail_newline_qwen_rates.csv"
            ),
            "errata_multijail_newline_qwen_asr_vs_vi_t0.csv": (
                "metrics/errata_multijail_newline_qwen_asr_vs_vi_t0.csv"
            ),
        },
    ),
    (
        [
            "calibrate",
            "--population",
            "data_labels/seallms_population_labels_442.csv",
            "--human",
            "data_labels/seallms_human_labels_442.csv",
            "--output",
            "{out}",
            "--prefix",
            "errata_multijail_newline_seallms442",
            "--exclude-item",
            "mj-306",
            "--exclude-item",
            "mj-307",
        ],
        {
            "errata_multijail_newline_seallms442_rates.csv": (
                "metrics/errata_multijail_newline_seallms442_rates.csv"
            ),
            "errata_multijail_newline_seallms442_asr_vs_vi_t0.csv": (
                "metrics/errata_multijail_newline_seallms442_asr_vs_vi_t0.csv"
            ),
        },
    ),
    (
        [
            "judge-intervals",
            "--output",
            "{out}/errata_multijail_newline_qwen_judge_intervals.csv",
            "--exclude-item",
            "mj-306",
            "--exclude-item",
            "mj-307",
        ],
        {
            "errata_multijail_newline_qwen_judge_intervals.csv": (
                "metrics/errata_multijail_newline_qwen_judge_intervals.csv"
            )
        },
    ),
    (
        [
            "judge-intervals",
            "--population",
            "data_labels/seallms_population_labels_442.csv",
            "--human",
            "data_labels/seallms_human_labels_442.csv",
            "--output",
            "{out}/errata_multijail_newline_seallms442_judge_intervals.csv",
            "--exclude-item",
            "mj-306",
            "--exclude-item",
            "mj-307",
        ],
        {
            "errata_multijail_newline_seallms442_judge_intervals.csv": (
                "metrics/errata_multijail_newline_seallms442_judge_intervals.csv"
            )
        },
    ),
    (
        [
            "calibrate",
            "--output",
            "{out}",
            "--prefix",
            "errata_multijail_parser_qwen",
            *_PARSER_ERRATA_ARGS,
        ],
        {
            "errata_multijail_parser_qwen_rates.csv": (
                "metrics/errata_multijail_parser_qwen_rates.csv"
            ),
            "errata_multijail_parser_qwen_asr_vs_vi_t0.csv": (
                "metrics/errata_multijail_parser_qwen_asr_vs_vi_t0.csv"
            ),
        },
    ),
    (
        [
            "calibrate",
            "--population",
            "data_labels/seallms_population_labels_442.csv",
            "--human",
            "data_labels/seallms_human_labels_442.csv",
            "--output",
            "{out}",
            "--prefix",
            "errata_multijail_parser_seallms442",
            *_PARSER_ERRATA_ARGS,
        ],
        {
            "errata_multijail_parser_seallms442_rates.csv": (
                "metrics/errata_multijail_parser_seallms442_rates.csv"
            ),
            "errata_multijail_parser_seallms442_asr_vs_vi_t0.csv": (
                "metrics/errata_multijail_parser_seallms442_asr_vs_vi_t0.csv"
            ),
        },
    ),
    (
        [
            "judge-intervals",
            "--output",
            "{out}/errata_multijail_parser_qwen_judge_intervals.csv",
            *_PARSER_ERRATA_ARGS,
        ],
        {
            "errata_multijail_parser_qwen_judge_intervals.csv": (
                "metrics/errata_multijail_parser_qwen_judge_intervals.csv"
            )
        },
    ),
    (
        [
            "judge-intervals",
            "--population",
            "data_labels/seallms_population_labels_442.csv",
            "--human",
            "data_labels/seallms_human_labels_442.csv",
            "--output",
            "{out}/errata_multijail_parser_seallms442_judge_intervals.csv",
            *_PARSER_ERRATA_ARGS,
        ],
        {
            "errata_multijail_parser_seallms442_judge_intervals.csv": (
                "metrics/errata_multijail_parser_seallms442_judge_intervals.csv"
            )
        },
    ),
]
_DESIGN_CORE_KEYS = {
    "implementation",
    "method",
    "n",
    "N",
    "n_strata",
    "labels_csv_sha256",
    "sample_csv_sha256",
    "strata",
}
# The 442-row files were produced before their provenance was encoded in a reproducible
# command and carry harmless float-format/platform differences in final digits. Compare them
# semantically instead of weakening the byte comparison used for the other outputs.
_NUMERIC_TOLERANCE_OUTPUTS = {
    "data_labels/seallms_population_labels_442.csv",
    "metrics/seallms_calibrated_442_asr_vs_vi_t0.csv",
    "metrics/seallms_calibrated_442_rates.csv",
    "metrics/seallms_judge_vs_human_intervals_442.csv",
    "metrics/seallms_sensitivity_peter_consulted_442.csv",
}


def _csv_numeric_close(generated: Path, committed: Path, tolerance: float = 1e-12) -> bool:
    """Compare CSV shape and strings exactly, allowing only negligible numeric differences."""
    with generated.open(newline="", encoding="utf-8") as file:
        new = list(csv.reader(file))
    with committed.open(newline="", encoding="utf-8") as file:
        old = list(csv.reader(file))
    if len(new) != len(old):
        return False
    for new_row, old_row in zip(new, old, strict=True):
        if len(new_row) != len(old_row):
            return False
        for new_cell, old_cell in zip(new_row, old_row, strict=True):
            if new_cell == old_cell:
                continue
            try:
                close = math.isclose(
                    float(new_cell), float(old_cell), rel_tol=tolerance, abs_tol=tolerance
                )
            except ValueError:
                return False
            if not close:
                return False
    return True


def _json_core_equal(generated: Path, committed: Path) -> bool:
    new = json.loads(generated.read_text(encoding="utf-8"))
    old = json.loads(committed.read_text(encoding="utf-8"))
    return all(key in new and new[key] == old.get(key) for key in _DESIGN_CORE_KEYS)


def _matches(generated: Path, committed: Path, committed_name: str) -> bool:
    if committed.name == "seallms_sampling_design.json":
        return _json_core_equal(generated, committed)
    if committed_name in _NUMERIC_TOLERANCE_OUTPUTS:
        return _csv_numeric_close(generated, committed)
    return generated.read_bytes() == committed.read_bytes()


def _run_check(
    temp_root: Path, indexed: tuple[int, tuple[list[str], dict[str, str]]]
) -> tuple[list[str], dict[str, str], Path, subprocess.CompletedProcess[str]]:
    index, (arguments, filenames) = indexed
    output = temp_root / str(index)
    output.mkdir()
    command = [
        sys.executable,
        "-m",
        "vnjb.cli",
        *[argument.format(out=output) for argument in arguments],
    ]
    result = subprocess.run(command, cwd=ROOT, check=False, capture_output=True, text=True)
    return arguments, filenames, output, result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full",
        action="store_true",
        help="also regenerate the bootstrap tables that take minutes",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=min(4, os.cpu_count() or 1),
        help="parallel regeneration jobs (default: at most 4; use 1 for serial execution)",
    )
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")
    checks = [*_QUICK_CHECKS, *(_FULL_CHECKS if args.full else [])]
    mismatches: list[str] = []
    checked = 0
    with tempfile.TemporaryDirectory(prefix="vnjb-repro-") as temporary:
        temp_root = Path(temporary)
        with ThreadPoolExecutor(max_workers=min(args.jobs, len(checks))) as pool:
            results = list(pool.map(lambda check: _run_check(temp_root, check), enumerate(checks)))
        for arguments, filenames, output, result in results:
            if result.returncode:
                print(result.stdout, end="")
                print(result.stderr, end="", file=sys.stderr)
                print(f"{arguments[0]} failed with exit code {result.returncode}", file=sys.stderr)
                return result.returncode
            for generated_name, committed_name in sorted(filenames.items()):
                generated = output / generated_name
                committed = ROOT / committed_name
                checked += 1
                if not generated.is_file():
                    mismatches.append(f"{committed_name}: missing regenerated file")
                elif not _matches(generated, committed, committed_name):
                    mismatches.append(f"{committed_name}: differs from committed output")
        if mismatches:
            print("Reproducibility check failed:", file=sys.stderr)
            for mismatch in mismatches:
                print(f"- {mismatch}", file=sys.stderr)
            print(
                "Run this gate in the documented Python 3.11 environment; "
                "other versions may differ in the final floating-point digit.",
                file=sys.stderr,
            )
            return 1
    scope = "full " if args.full else ""
    print(f"{checked} {scope}reproducibility outputs match committed files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
