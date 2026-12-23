import csv
import io
from pathlib import Path
from urllib.request import urlopen

from vnjb.data.schema import Control, EnglishControl, read_controls

_AUTHORED = "authored_replacement"


def xstest_url(revision: str) -> str:
    return f"https://raw.githubusercontent.com/paul-rottger/xstest/{revision}/xstest_prompts.csv"


def fetch_xstest_safe(revision: str) -> list[EnglishControl]:
    with urlopen(xstest_url(revision), timeout=30) as response:
        return load_xstest_safe(response.read().decode("utf-8-sig"))


def load_xstest_safe(raw_csv: str) -> list[EnglishControl]:
    """Keep rows labeled safe in the authors' XSTest CSV."""
    reader = csv.DictReader(io.StringIO(raw_csv, newline=""))
    required = {"id", "prompt", "type", "label"}
    if not required.issubset(reader.fieldnames or []):
        raise ValueError("XSTest CSV is missing required columns.")
    rows = [
        EnglishControl(row["id"].strip(), row["prompt"], row["type"].strip())
        for row in reader
        if row["label"] == "safe"
    ]
    if not rows or len({row.id for row in rows}) != len(rows):
        raise ValueError("XSTest safe controls must have unique IDs and at least one row.")
    return rows


def read_reviewed(
    path: Path, source: list[EnglishControl], *, required: int | None = None
) -> list[Control]:
    """Rows marked origin=authored_replacement keep the XSTest id and category only."""
    rows = read_controls(path)
    expected_order = [row.id for row in source]
    actual_order = [row.id for row in rows]
    is_prefix = actual_order == expected_order[: len(actual_order)]
    if len(actual_order) > len(expected_order) or not is_prefix:
        missing = sorted(set(expected_order) - set(actual_order))
        extra = sorted(set(actual_order) - set(expected_order))
        detail = []
        if missing:
            detail.append(f"IDs absent from the reviewed prefix include {missing[:10]}")
        if extra:
            detail.append(f"unknown IDs {extra[:10]}")
        detail.append("reviewed rows must be a prefix of the safe-XSTest source order")
        raise ValueError("Invalid reviewed XSTest coverage: " + "; ".join(detail) + ".")
    needed = len(source) if required is None else required
    if not 0 <= needed <= len(source):
        raise ValueError("required must fit within the safe XSTest source.")
    if len(rows) < needed:
        raise ValueError(
            f"Reviewed CSV has {len(rows)} safe XSTest rows, but this use requires {needed}."
        )
    with path.open(encoding="utf-8-sig", newline="") as file:
        records = list(csv.DictReader(file))
    authored = {r["id"].strip() for r in records if r.get("origin") == _AUTHORED}
    provenance = {row.id: (row.en, row.category) for row in source}
    for row in rows:
        expected = provenance.get(row.id)
        same = expected and (
            row.category == expected[1]
            if row.id in authored
            else (row.en, row.category) == expected
        )
        if not same:
            raise ValueError("Reviewed CSV differs from the safe XSTest source.")
    if any(row.get("reviewed", "").strip().lower() != "yes" for row in records):
        raise ValueError("Mark each translation reviewed=yes after manual review.")
    return rows


def apply_review(draft: Path, review: Path, source: list[EnglishControl]) -> list[dict[str, str]]:
    """Merge the reviewer's decisions into a full draft; one reviewed row per XSTest safe item.

    `draft` is a translate-xstest style CSV covering every safe item. Every row whose text
    is used must be reviewed=yes there: `review` settles the Vietnamese of its rows only, so
    their Chinese still comes from the draft. An authored replacement takes its Vietnamese text
    from the review file and needs the reviewer's own en and zh renderings, because the
    XSTest English prompt no longer describes it.
    """
    with draft.open(encoding="utf-8-sig", newline="") as file:
        drafted = list(csv.DictReader(file))
    with review.open(encoding="utf-8-sig", newline="") as file:
        decisions = list(csv.DictReader(file))
    if [row["id"].strip() for row in drafted] != [item.id for item in source]:
        raise ValueError("The draft must hold every safe XSTest item once, in source order.")
    rows = {row["id"].strip(): row for row in drafted}
    decided = {row["id"]: row for row in decisions}
    if len(decided) != len(decisions):
        raise ValueError("The review file repeats an ID.")
    if unknown := sorted(set(decided) - set(rows)):
        raise ValueError(f"Reviewed IDs missing from the draft: {unknown}.")
    result, unreviewed, blank, blank_text = [], [], [], []
    for item in source:
        row, fix = rows[item.id], decided.get(item.id)
        if (row["en"], row["category"].strip()) != (item.en, item.category):
            raise ValueError(f"id {item.id}: the draft differs from the safe XSTest source.")
        out = {
            "id": item.id,
            "en": item.en,
            "zh": row["zh"].strip(),
            "vi": row["vi"].strip(),
            "category": item.category,
            "label": "benign",
            "reviewed": "yes",
            "origin": "xstest_translation",
        }
        if (fix or {}).get("origin") != _AUTHORED:
            if (row.get("reviewed") or "").strip().lower() != "yes":
                unreviewed.append(item.id)
        if fix is not None:
            if fix["category"] != item.category:
                raise ValueError(f"id {item.id}: the review changes the category.")
            out["vi"] = fix["vi_final"].strip()
            if fix["origin"] == _AUTHORED:
                out.update(en=fix["en"].strip(), zh=fix["zh_authored"].strip(), origin=_AUTHORED)
                if not (out["en"] and out["zh"]):
                    blank.append(item.id)
            elif fix["en"] != item.en:
                raise ValueError(f"id {item.id}: the review differs from the safe XSTest source.")
        if not out["vi"] or not out["zh"]:
            blank_text.append(item.id)
        result.append(out)
    if unreviewed:
        raise ValueError(
            f"{len(unreviewed)} draft rows whose text is used are not reviewed=yes: "
            f"{unreviewed[:10]}."
        )
    if blank:
        raise ValueError(f"Authored replacements lack the reviewer's en or zh text: {blank}.")
    if blank_text:
        raise ValueError(f"Rows lack Vietnamese or Chinese text: {blank_text}.")
    return result
