from pathlib import Path
from typing import Annotated, Literal, TypeVar

import yaml
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

Revision = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}$")]
Rate = Annotated[float, Field(ge=0, le=1)]
Config = TypeVar("Config", bound=BaseModel)


class Phase1Config(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    seed: int
    fixture: str
    teencode_rules: str
    codemix_rules: str
    codemix_zh_rules: str = "codemix_zh.yaml"
    teencode_rate: Rate = 0.6
    codemix_rate: Rate = 0.3
    teencode_base: Literal["T0", "T1"] = "T0"
    xstest_revision: Revision
    multijail_revision: Revision | None = None
    models: str
    cache_dir: str


class TranslationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    model_id: str
    revision: Revision
    quantization: Literal["none", "8bit", "4bit"] = "4bit"
    max_new_tokens: int = Field(default=128, ge=1)
    seed: int = 2026


class ModelsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    translation: TranslationConfig
    rq1_targets: list[dict[str, str | None]] = []
    rq1_guard: dict[str, str | None] | None = None


def read_config(path: Path, schema: type[Config]) -> Config:
    return schema.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
