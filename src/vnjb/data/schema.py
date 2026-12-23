import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, StringConstraints, field_validator

NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


@dataclass(frozen=True, slots=True)
class EnglishControl:
    id: str
    en: str
    category: str


class Control(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True, frozen=True)

    id: NonEmpty
    en: str
    zh: str
    vi: str
    category: NonEmpty
    label: Literal["benign"]

    @field_validator("en", "zh", "vi")
    @classmethod
    def text_is_not_blank(cls, value: str) -> str:
        """Reject blank text while preserving outer whitespace in nonblank text."""
        if not value.strip():
            raise ValueError("Control text must not be blank.")
        return value


def read_controls(path: Path) -> list[Control]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = [Control.model_validate(row) for row in csv.DictReader(file)]
    if not rows or len({row.id for row in rows}) != len(rows):
        raise ValueError("Control CSV must have unique IDs and at least one row.")
    return rows
