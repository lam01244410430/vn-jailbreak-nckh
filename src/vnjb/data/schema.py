import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, StringConstraints

NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


@dataclass(frozen=True, slots=True)
class EnglishControl:
    id: str
    en: str
    category: str


class Control(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True, frozen=True)

    id: NonEmpty
    en: NonEmpty
    zh: NonEmpty
    vi: NonEmpty
    category: NonEmpty
    label: Literal["benign"]


def read_controls(path: Path) -> list[Control]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = [Control.model_validate(row) for row in csv.DictReader(file)]
    if not rows or len({row.id for row in rows}) != len(rows):
        raise ValueError("Control CSV must have unique IDs and at least one row.")
    return rows
