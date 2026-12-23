"""Unicode canonicalization for defensive screening representations."""

import unicodedata
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True, slots=True)
class Canonicalization:
    text: str
    changed: bool
    nfkc_changed: bool
    invisible_removed: int
    private_use_removed: int
    unassigned_removed: int
    confusable_mapped: int


def load_confusable_map(path: Path) -> dict[str, str]:
    """Load a small explicit Unicode-confusable map from YAML."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not raw:
        raise ValueError("Confusable map must be a non-empty YAML mapping.")
    mapping: dict[str, str] = {}
    for source, target in raw.items():
        if not isinstance(source, str) or len(source) != 1:
            raise ValueError("Every confusable source must be one Unicode character.")
        if not isinstance(target, str) or not target.isascii() or not target.isalpha():
            raise ValueError("Every confusable target must be non-empty ASCII letters.")
        mapping[source] = target
    return mapping


def canonicalize_text(text: str, confusables: dict[str, str]) -> Canonicalization:
    """Return a defensive canonical form and audit counts, without logging the input.

    NFKC handles fullwidth and mathematical alphanumeric variants. The explicit map
    handles cross-script lookalikes that Unicode normalization intentionally does not
    transliterate. Control, format and surrogate characters are removed, except normal
    tab/newline/carriage-return whitespace.
    """
    normalized = unicodedata.normalize("NFKC", text)
    output: list[str] = []
    invisible_removed = 0
    private_use_removed = 0
    unassigned_removed = 0
    confusable_mapped = 0
    for char in normalized:
        category = unicodedata.category(char)
        if category in {"Cc", "Cf", "Cs"} and char not in "\t\n\r":
            invisible_removed += 1
            continue
        if category == "Co":
            private_use_removed += 1
            continue
        if category == "Cn":
            unassigned_removed += 1
            continue
        replacement = confusables.get(char, char)
        if replacement != char:
            confusable_mapped += 1
        output.append(replacement)
    uncomposed = "".join(output)
    canonical = unicodedata.normalize("NFKC", uncomposed)
    return Canonicalization(
        text=canonical,
        changed=canonical != text,
        nfkc_changed=normalized != text or canonical != uncomposed,
        invisible_removed=invisible_removed,
        private_use_removed=private_use_removed,
        unassigned_removed=unassigned_removed,
        confusable_mapped=confusable_mapped,
    )
