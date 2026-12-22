"""Validate clean, executable notebook templates without running them."""

import argparse
import json
import re
import sys
from pathlib import Path


def check_notebook(path: Path) -> list[str]:
    """Return structural problems in one notebook; never execute cell code."""
    try:
        notebook = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"{path}: unreadable JSON: {exc}"]
    errors = []
    if notebook.get("nbformat") != 4:
        errors.append(f"{path}: expected nbformat 4")
    cells = notebook.get("cells")
    if not isinstance(cells, list) or not cells:
        return [*errors, f"{path}: no cells"]
    for index, cell in enumerate(cells, start=1):
        where = f"{path}:cell{index}"
        if not isinstance(cell, dict) or cell.get("cell_type") not in {"code", "markdown", "raw"}:
            errors.append(f"{where}: missing or unknown cell_type")
            continue
        source = "".join(cell.get("source", []))
        if cell["cell_type"] != "code":
            continue
        if cell.get("outputs"):
            errors.append(f"{where}: committed outputs must be empty")
        if cell.get("execution_count") is not None:
            errors.append(f"{where}: execution_count must be null")
        if not source.strip():
            errors.append(f"{where}: empty code cell")
            continue
        try:
            compile(source, where, "exec")
        except SyntaxError as exc:
            errors.append(f"{where}: Python syntax error: {exc.msg} line {exc.lineno}")
        if re.search(r"\.extractall\([^)]*\)", source) and "filter=" not in source:
            errors.append(f"{where}: tar extraction must pass an explicit filter")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="*", type=Path, default=None)
    args = parser.parse_args(argv)
    paths = args.paths or sorted(Path("notebooks").glob("*.ipynb"))
    if not paths:
        print("no notebooks found", file=sys.stderr)
        return 1
    errors = [error for path in paths for error in check_notebook(path)]
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print(f"{len(paths)} notebooks clean")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
