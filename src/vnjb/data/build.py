import hashlib
import json
import platform
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from vnjb.config import Phase1Config
from vnjb.data.schema import Control
from vnjb.models.cache import atomic_file
from vnjb.transforms.compose import variants

_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("condition", pa.string()),
        ("prompt", pa.string()),
        ("category", pa.string()),
        ("label", pa.string()),
        ("item_id", pa.string()),
        ("text", pa.string()),
        ("source", pa.string()),
        ("tags", pa.list_(pa.string())),
        (
            "params",
            pa.struct(
                [
                    ("seed", pa.int64()),
                    ("teencode_rate", pa.float64()),
                    ("codemix_rate", pa.float64()),
                    ("teencode_base", pa.string()),
                ]
            ),
        ),
    ]
)


def provenance(
    config_path: Path,
    config: Phase1Config,
    inputs: Mapping[str, Path],
    *,
    source: str,
    limit: int | None,
    model: dict[str, object] | None,
) -> dict[str, object]:
    dirty = None
    try:
        git = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=config_path.parent,
            capture_output=True,
            text=True,
        )
        commit = git.stdout.strip() if git.returncode == 0 else None
        if commit is not None:
            status = subprocess.run(
                ["git", "--no-optional-locks", "status", "--porcelain"],
                cwd=config_path.parent,
                capture_output=True,
                text=True,
            )
            if status.returncode == 0:
                dirty = bool(status.stdout.strip())
    except FileNotFoundError:
        commit = None
    return {
        "config": config.model_dump(),
        "git_commit": commit,
        "git_dirty": dirty,
        "python": platform.python_version(),
        "inputs_sha256": {
            name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in inputs.items()
        },
        "source": source,
        "limit": limit,
        "model": model,
        "quantization": model["quantization"] if model is not None else None,
    }


def write_prompts(
    rows: Sequence[Control],
    config: Phase1Config,
    teencode_rules: Mapping[str, Sequence[str]],
    codemix_rules: Mapping[str, str],
    metadata: dict[str, object],
    output: Path,
    codemix_zh_rules: Mapping[str, str] | None = None,
    aligned: Mapping[str, Mapping[str, Mapping[str, str]]] | None = None,
) -> int:
    """aligned, if given, holds per-item {'en': rules, 'zh': rules} replacing the dictionaries."""
    records = []
    params = config.model_dump(include={"seed", "teencode_rate", "codemix_rate", "teencode_base"})
    for row in rows:
        texts = variants(
            row.en,
            row.zh,
            row.vi,
            teencode_rules=teencode_rules,
            codemix_rules=aligned[row.id]["en"] if aligned else codemix_rules,
            codemix_zh_rules=aligned[row.id]["zh"] if aligned else codemix_zh_rules,
            teencode_base=config.teencode_base,
            teencode_rate=config.teencode_rate,
            codemix_rate=config.codemix_rate,
            seed=f"{config.seed}:{row.id}",
        )
        records.extend(
            {
                "id": row.id,
                "condition": condition,
                "prompt": prompt,
                "category": row.category,
                "label": row.label,
                "item_id": row.id,
                "text": prompt,
                "source": metadata["source"],
                "tags": [row.category],
                "params": params,
            }
            for condition, prompt in texts.items()
        )
    metadata_json = json.dumps(metadata, sort_keys=True, ensure_ascii=False)
    schema = _SCHEMA.with_metadata({"vnjb": metadata_json})
    table = pa.Table.from_pylist(records, schema=schema)
    with atomic_file(output) as stream:
        pq.write_table(table, stream)
    return len(records)
