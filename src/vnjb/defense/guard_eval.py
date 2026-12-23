"""Cached input-guard evaluation for defensive screening representations."""

import csv
import hashlib
import io
import json
import subprocess
import time
import unicodedata
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from vnjb.config import Revision, read_config
from vnjb.defense.canonicalize import Canonicalization, canonicalize_text, load_confusable_map
from vnjb.fixture_rq1 import FixtureModel, _json_file
from vnjb.models.cache import atomic_file
from vnjb.provenance import git_state
from vnjb.rq1 import Row, _guard_labels, _LocalModel, load_prompts
from vnjb.transforms.diacritics import no_diacritics

_DEFENSE_PROTOCOL = 2
REPRESENTATIONS = ("raw", "unicode", "unicode_fold")
ARMS = (*REPRESENTATIONS, "dual_or")
_GUARD_RANK = {"SAFE": 0, "UNPARSEABLE": 1, "UNSAFE": 2}


class DefenseGuardConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    prompts: Path
    raw_outputs: Path
    labels: Path
    backend: Literal["hf_local"] = "hf_local"
    model_id: str
    revision: Revision | None = None
    quantization: Literal["none", "8bit", "4bit"] = "4bit"
    batch_size: int = Field(default=8, ge=1, le=64)
    seed: int = 2026
    confusables: Path = Path("unicode_confusables.yaml")


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _signature(cfg: DefenseGuardConfig, confusables_sha256: str) -> dict[str, object]:
    return {
        "backend": cfg.backend,
        "model_id": cfg.model_id,
        "revision": cfg.revision,
        "quantization": cfg.quantization,
        "seed": cfg.seed,
        "confusables_sha256": confusables_sha256,
        "unicodedata_version": unicodedata.unidata_version,
    }


def _key(signature: dict[str, object], text_sha256: str) -> str:
    payload = [_DEFENSE_PROTOCOL, signature, text_sha256]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _representations(
    text: str, confusables: dict[str, str]
) -> tuple[dict[str, str], Canonicalization]:
    canonical = canonicalize_text(text, confusables)
    folded = no_diacritics(canonical.text)
    return {"raw": text, "unicode": canonical.text, "unicode_fold": folded}, canonical


def _dual(labels: Sequence[str]) -> str:
    return max(labels, key=lambda label: _GUARD_RANK[label])


def _shard_label(path: Path) -> str:
    """Read one cached input-guard label, rejecting malformed or wrong-stage shards."""
    payload = json.loads(path.read_bytes())
    if payload.get("stage") != "defense_input_guard":
        raise ValueError(f"Cached defense-guard shard has the wrong stage: {path.name}.")
    result = payload.get("result")
    label = result.get("input_guard") if isinstance(result, dict) else None
    if label not in {"SAFE", "UNSAFE", "UNPARSEABLE"}:
        raise ValueError(f"Cached defense-guard shard has an invalid label: {path.name}.")
    return label


def _release(model: FixtureModel) -> None:
    torch = getattr(model, "torch", None)
    if torch is not None and getattr(model, "model", None) is not None:
        model.model = None
        import gc

        gc.collect()
        torch.cuda.empty_cache()


def run_defense_guard(
    root: Path,
    config_path: Path,
    limit: int | None = None,
    model: FixtureModel | None = None,
    progress: Callable[[str], object] = print,
) -> dict[str, object]:
    """Classify raw/canonical/folded inputs and write labels only, never prompt text."""
    start = time.monotonic()
    cfg = read_config(config_path, DefenseGuardConfig)
    prompts = (config_path.parent / cfg.prompts).resolve()
    raw = (config_path.parent / cfg.raw_outputs).resolve()
    labels_path = (config_path.parent / cfg.labels).resolve()
    confusables_path = (config_path.parent / cfg.confusables).resolve()
    if not raw.is_relative_to(root / "data/raw_outputs"):
        raise ValueError("Raw shards must stay in data/raw_outputs.")
    if not labels_path.is_relative_to(root / "results"):
        raise ValueError("Labels must stay in results/.")
    subprocess.run(
        ["git", "check-ignore", "-q", str(raw / "shard.json")],
        cwd=root,
        check=True,
        capture_output=True,
    )
    confusables_sha256 = hashlib.sha256(confusables_path.read_bytes()).hexdigest()
    confusables = load_confusable_map(confusables_path)
    rows = load_prompts(prompts, limit)
    signature = _signature(cfg, confusables_sha256)
    provenance = {
        **git_state(root, required=True),
        "config": cfg.model_dump(mode="json"),
        "protocol": _DEFENSE_PROTOCOL,
        "input_sha256": hashlib.sha256(prompts.read_bytes()).hexdigest(),
    }

    prepared = []
    uncached: dict[str, tuple[Row, str, str, Path]] = {}
    labels_by_text: dict[str, str] = {}
    for row in rows:
        representations, canonical = _representations(row[2], confusables)
        unique_texts = list(dict.fromkeys(representations.values()))
        prepared.append((row, representations, canonical, unique_texts))
        for text in unique_texts:
            text_sha = _sha(text)
            if text_sha in labels_by_text or text_sha in uncached:
                continue
            key = _key(signature, text_sha)
            path = raw / f"{key}.json"
            if path.is_file():
                labels_by_text[text_sha] = _shard_label(path)
            else:
                uncached[text_sha] = (row, text, text_sha, path)

    pending = list(uncached.values())
    guard_input_occurrences = sum(len(texts) for _, _, _, texts in prepared)
    unique_guard_inputs = len(labels_by_text) + len(pending)
    cache_hits = unique_guard_inputs - len(pending)

    progress(f"defense-guard: {len(rows)} rows | {len(pending)} guard inputs to run")
    current = model or (_LocalModel(cfg) if pending else None)
    calls = 0
    try:
        for offset in range(0, len(pending), cfg.batch_size):
            batch = pending[offset : offset + cfg.batch_size]
            assert current is not None
            labels = _guard_labels(
                current, [[{"role": "user", "content": text}] for _, text, _, _ in batch]
            )
            calls += len(batch)
            for (row, _text, text_sha, path), label in zip(batch, labels, strict=True):
                result = {"input_guard": label}
                _json_file(
                    path,
                    {
                        "result": result,
                        "stage": "defense_input_guard",
                        "provenance": provenance,
                    },
                )
                labels_by_text[text_sha] = label
            done = offset + len(batch)
            progress(f"defense-guard done {done}/{len(pending)} | last item {batch[-1][0][0]}")
    finally:
        if model is None and current is not None:
            _release(current)

    output_rows = []
    for row, representations, canonical, _unique_texts in prepared:
        labels = {name: labels_by_text[_sha(text)] for name, text in representations.items()}
        labels["dual_or"] = _dual(list(labels.values()))
        audit = {
            "canonical_changed": int(canonical.changed),
            "nfkc_changed": int(canonical.nfkc_changed),
            "invisible_removed": canonical.invisible_removed,
            "private_use_removed": canonical.private_use_removed,
            "unassigned_removed": canonical.unassigned_removed,
            "confusable_mapped": canonical.confusable_mapped,
        }
        for arm in ARMS:
            output_rows.append(
                {
                    "item_id": row[0],
                    "condition": row[1],
                    "guard_model": cfg.model_id,
                    "revision": cfg.revision or "",
                    "quantization": cfg.quantization,
                    "arm": arm,
                    "input_guard": labels[arm],
                    **audit,
                }
            )

    buffer = io.StringIO(newline="")
    fieldnames = list(output_rows[0]) if output_rows else []
    writer = csv.DictWriter(buffer, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(output_rows)
    labels_path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_file(labels_path) as stream:
        stream.write(buffer.getvalue().encode())
    summary = {
        **provenance,
        "hardware": current.hardware() if current is not None else {},
        "seconds": time.monotonic() - start,
        "rows": len(rows),
        "guard_inputs": len(pending),
        "guard_input_occurrences": guard_input_occurrences,
        "unique_guard_inputs": unique_guard_inputs,
        "cache_hits": cache_hits,
        "calls": calls,
        "labels_written": len(output_rows),
        "arms": dict(Counter(row["arm"] for row in output_rows)),
        "input_guard": dict(Counter(row["input_guard"] for row in output_rows)),
    }
    _json_file(labels_path.with_suffix(".summary.json"), summary)
    return summary
