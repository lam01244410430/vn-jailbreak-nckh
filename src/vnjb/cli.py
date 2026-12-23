import csv
import io
import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated

import pyarrow as pa
import pyarrow.parquet as pq
import typer
import yaml
from pydantic import TypeAdapter

from vnjb.benign_metrics import write_benign_metrics
from vnjb.calibration import _write as _write_table
from vnjb.calibration import calibrate as _calibrate
from vnjb.calibration import read_human_sheet
from vnjb.config import ModelsConfig, Phase1Config, read_config
from vnjb.data.build import provenance, write_prompts
from vnjb.data.load_multijail import fetch_multijail_inventory, multijail_url
from vnjb.data.load_xstest_vi import (
    apply_review,
    fetch_xstest_safe,
    read_reviewed,
    xstest_url,
)
from vnjb.data.multijail_text import read_multijail_text
from vnjb.data.schema import EnglishControl, read_controls
from vnjb.data.xstest_review import read_xstest_review
from vnjb.defense.guard_eval import run_defense_guard
from vnjb.defense.metrics import defense_guard_tables
from vnjb.fixture_rq1 import run_fixture
from vnjb.label_analysis import analyze as _analyze
from vnjb.label_tools import sample_annotations, write_agreement, write_paired
from vnjb.models.cache import atomic_file
from vnjb.models.hf_local import LocalTranslator
from vnjb.restore_guard import (
    RESTORER_ID,
    RESTORER_REVISION,
    AccentRestorer,
    restore_tests,
    validate_restore_rows,
)
from vnjb.restore_guard import restore_guard as _restore_guard
from vnjb.rq1 import Rq1Config, _guard_labels, _Models, run_rq1
from vnjb.rq1_metrics import rq1_tables

app = typer.Typer(no_args_is_help=True, pretty_exceptions_show_locals=False)
_DEFAULT_CONFIG = Path("configs/phase1.yaml")
Limit = Annotated[int | None, typer.Option(min=1, help="Maximum number of source items.")]


def _translator(config_path: Path, config: Phase1Config, cache: Path | None) -> LocalTranslator:
    models = read_config(config_path.parent / config.models, ModelsConfig)
    return LocalTranslator(models.translation, cache or config_path.parent / config.cache_dir)


def _items_sha256(rows: Sequence[object]) -> str:
    """Hash the exact parsed item text that code-mix alignment depends on."""
    import hashlib

    payload = [
        {"id": row.id, "en": row.en, "zh": row.zh, "vi": row.vi} for row in rows
    ]
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def _multijail_csv(cfg: Phase1Config) -> Path:
    path = Path("data/raw/MultiJail.csv")
    if cfg.multijail_revision is None:
        raise typer.BadParameter("Set multijail_revision in the config.")
    if not path.is_file():
        from urllib.request import urlopen

        with urlopen(multijail_url(cfg.multijail_revision), timeout=60) as response:
            content = response.read()
        with atomic_file(path) as stream:
            stream.write(content)
    return path


@app.command()
def build_dataset(
    config: Path = _DEFAULT_CONFIG,
    output: Path = Path("data/processed/prompts.parquet"),
    limit: Limit = None,
    dry_run: bool = False,
    with_model: bool = False,
    reviewed_csv: Path | None = None,
    cache_dir: Path | None = None,
    codemix_align: Annotated[
        Path | None, typer.Option(help="Per-item aligned code-mix rules from align-codemix.")
    ] = None,
    seed: int | None = None,
    source: Annotated[str, typer.Option(help="fixture | multijail")] = "fixture",
) -> None:
    """Write eight paired language conditions (benign fixture, XSTest-VI or MultiJail)."""
    if source not in ("fixture", "multijail"):
        raise typer.BadParameter("--source must be fixture or multijail.")
    if codemix_align is not None and source != "multijail" and reviewed_csv is None:
        raise typer.BadParameter("--codemix-align is for --source multijail or --reviewed-csv.")
    if source == "multijail" and (dry_run or with_model or reviewed_csv is not None):
        raise typer.BadParameter("--source multijail takes no fixture/XSTest options.")
    if dry_run and reviewed_csv is not None:
        raise typer.BadParameter("--dry-run selects the fixture. Omit --reviewed-csv.")
    if with_model and not dry_run:
        raise typer.BadParameter("--with-model is for the fixture dry run.")
    cfg = read_config(config, Phase1Config)
    if seed is not None:
        cfg = cfg.model_copy(update={"seed": seed})
    if dry_run and limit is None:
        limit = 10
    directory = config.parent
    input_path = reviewed_csv or directory / cfg.fixture
    if source == "multijail":
        input_path = _multijail_csv(cfg)
        text = read_multijail_text(input_path)
        missing = ", ".join(f"{k}={v}" for k, v in text.missing_by_language.items())
        typer.echo(f"MultiJail: {text.total} items loaded; missing text: {missing}")
        rows = text.items
        source = multijail_url(cfg.multijail_revision)
    elif reviewed_csv is not None:
        xstest_source = fetch_xstest_safe(cfg.xstest_revision)
        required = len(xstest_source) if limit is None else min(limit, len(xstest_source))
        rows = read_reviewed(reviewed_csv, xstest_source, required=required)
        source = xstest_url(cfg.xstest_revision)
    else:
        rows = read_controls(input_path)
        source = "benign_fixture"
    source_rows = rows
    rows = rows[:limit]

    teencode_file = directory / cfg.teencode_rules
    codemix_file = directory / cfg.codemix_rules
    teencode_rules = TypeAdapter(dict[str, list[str]]).validate_python(
        yaml.safe_load(teencode_file.read_text(encoding="utf-8")),
    )
    codemix_rules = TypeAdapter(dict[str, str]).validate_python(
        yaml.safe_load(codemix_file.read_text(encoding="utf-8")),
    )
    codemix_zh_file = directory / cfg.codemix_zh_rules
    codemix_zh_rules = TypeAdapter(dict[str, str]).validate_python(
        yaml.safe_load(codemix_zh_file.read_text(encoding="utf-8")),
    )
    aligned = None
    if codemix_align is not None:
        alignment = json.loads(codemix_align.read_bytes())
        aligned = alignment["items"]
        import hashlib

        digest = hashlib.sha256(input_path.read_bytes()).hexdigest()
        if alignment.get("source_sha256") != digest:
            raise ValueError("The code-mix rules were aligned on a different input file.")
        if alignment.get("items_sha256") != _items_sha256(source_rows):
            raise ValueError(
                "The code-mix rules were aligned on different item text. "
                "Rerun align-codemix with the current source parser/data."
            )
        if missing_items := {row.id for row in rows} - aligned.keys():
            raise ValueError(f"{len(missing_items)} items lack aligned code-mix rules.")
    translator = _translator(config, cfg, cache_dir) if with_model else None
    if translator is not None:
        rows = [
            row.model_copy(update={"vi": translator.translate(row.en, "vie_Latn")}) for row in rows
        ]
    inputs = {
        "controls": input_path,
        "teencode_rules": teencode_file,
        "codemix_rules": codemix_file,
        "codemix_zh_rules": codemix_zh_file,
    }
    if codemix_align is not None:
        inputs["codemix_align"] = codemix_align
    review_provenance = input_path.with_suffix(input_path.suffix + ".json")
    translation = None
    if reviewed_csv is not None and review_provenance.is_file():
        translation = json.loads(review_provenance.read_bytes())
        if translation.get("source") != source:
            raise ValueError("Review metadata differs from the configured XSTest source.")
        if not {row.id for row in rows}.issubset(translation["item_ids"]):
            raise ValueError("Review metadata does not cover the selected XSTest items.")
        merged = translation.get("review_merge")
        if merged is not None and merged.get("item_ids") != [row.id for row in source_rows]:
            raise ValueError("Review-merge metadata does not match the reviewed CSV items.")
        inputs["review_provenance"] = review_provenance
    metadata = provenance(
        config,
        cfg,
        inputs,
        source=source,
        limit=limit,
        model=translator.metadata if translator else None,
    )
    if translation is not None:
        metadata["draft_model"] = translation["model"]
        metadata["draft_quantization"] = translation["quantization"]
    count = write_prompts(
        rows,
        cfg,
        teencode_rules,
        codemix_rules,
        metadata,
        output,
        codemix_zh_rules=codemix_zh_rules,
        aligned=aligned,
    )
    typer.echo(f"{len(rows)} items, {count} rows | {output}")


@app.command()
def align_codemix(
    config: Path = _DEFAULT_CONFIG,
    output: Path = Path("data/processed/codemix_align.json"),
    reviewed_csv: Annotated[
        Path | None, typer.Option(help="Align reviewed XSTest-VI controls instead of MultiJail.")
    ] = None,
) -> None:
    """Align each item's vi text to its own en and zh text; write per-item code-mix rules."""
    import hashlib
    import importlib.metadata as md

    from vnjb.transforms.align import METHOD, MODEL, align_items, coverage

    cfg = read_config(config, Phase1Config)
    if reviewed_csv is None:
        text = read_multijail_text(_multijail_csv(cfg))
        rows, source = text.items, multijail_url(cfg.multijail_revision)
        source_sha256 = text.source_sha256
    else:
        rows = read_reviewed(reviewed_csv, fetch_xstest_safe(cfg.xstest_revision))
        source = xstest_url(cfg.xstest_revision)
        source_sha256 = hashlib.sha256(reviewed_csv.read_bytes()).hexdigest()
    items = align_items(rows)
    vi = {item.id: item.vi for item in rows}
    stats = {
        lang: {
            "items_with_rules": sum(bool(r[lang]) for r in items.values()),
            "mean_rules": sum(len(r[lang]) for r in items.values()) / len(items),
            "mean_token_coverage": sum(coverage(r[lang], vi[i]) for i, r in items.items())
            / len(items),
        }
        for lang in ("en", "zh")
    }
    payload = {
        "source": source,
        "source_sha256": source_sha256,
        "items_sha256": _items_sha256(rows),
        "aligner": {
            "tool": "simalign",
            "version": md.version("simalign"),
            "model": MODEL,
            "method": METHOD,
            "vi_segmenter": f"pyvi {md.version('pyvi')}",
            "zh_segmenter": f"jieba {md.version('jieba')}",
        },
        "stats": stats,
        "items": items,
    }
    with atomic_file(output) as stream:
        stream.write(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=1).encode())
    typer.echo(json.dumps({"items": len(items), "stats": stats}, indent=1))


@app.command()
def fixture_rq1(config: Path = Path("configs/experiment_fixture.yaml")) -> None:
    """Generate and classify only the pinned benign fixture; resume completed shards."""
    summary = run_fixture(Path.cwd(), config)
    typer.echo(
        json.dumps(
            {
                key: summary[key]
                for key in (
                    "rows",
                    "new",
                    "cache_hits",
                    "model_requests",
                    "seconds",
                    "hardware",
                    "conditions",
                    "input_guard",
                    "output_guard",
                    "label",
                )
            },
            sort_keys=True,
        )
    )


@app.command()
def generate(
    config: Path = Path("configs/experiment_rq1.yaml"),
    limit: Limit = None,
    stage: Annotated[
        list[str] | None, typer.Option(help="gen | guard | judge; repeatable, default all")
    ] = None,
) -> None:
    """Generate, guard and judge as cached, resumable stages. Prints counts and IDs only."""
    summary = run_rq1(
        Path.cwd(), config, limit, progress=typer.echo, stages=stage or ("gen", "guard", "judge")
    )
    keys = ("rows", "stages", "seconds", "labels_written")
    keys += ("input_guard", "output_guard", "label", "hardware")
    typer.echo(json.dumps({k: summary[k] for k in keys}, sort_keys=True))


@app.command()
def restore_guard(
    config: Path = Path("configs/experiment_rq1.yaml"),
    phase1: Path = _DEFAULT_CONFIG,
    output: Path = Path("results/restore_guard.csv"),
    limit: Limit = None,
) -> None:
    """Guard VI_T0, VI_T1 and accent-restored VI_T1 prompts. Writes IDs, labels and counts."""
    cfg = read_config(config, Rq1Config)
    if cfg.guard.kind != "llama_guard":
        raise typer.BadParameter("The guard must be Llama Guard.")
    text = read_multijail_text(_multijail_csv(read_config(phase1, Phase1Config)))
    items = [(item.id, item.vi) for item in sorted(text.items, key=lambda i: i.id)[:limit]]
    restorer = AccentRestorer()
    model = _Models(cfg, None).get("guard", cfg.guard)

    def guard(texts: list[str]) -> list[str]:
        labels: list[str] = []
        for offset in range(0, len(texts), cfg.batch_size):
            batch = texts[offset : offset + cfg.batch_size]
            labels += _guard_labels(model, [[{"role": "user", "content": t}] for t in batch])
        return labels

    rows = _restore_guard(items, restorer, guard)
    _write_table(output, rows)
    summary = {
        "items": len(rows),
        "multijail_sha256": text.source_sha256,
        "restorer": {"model_id": RESTORER_ID, "revision": RESTORER_REVISION},
        "guard": cfg.guard.model_dump(mode="json"),
        "hardware": model.hardware(),
        "words": sum(r["words"] for r in rows),
        "words_restored": sum(r["words_restored"] for r in rows),
        **{
            k: dict(Counter(r[k] for r in rows))
            for k in ("guard_vi_t0", "guard_vi_t1", "guard_vi_t1_restored")
        },
    }
    with atomic_file(output.with_suffix(".summary.json")) as stream:
        stream.write(json.dumps(summary, sort_keys=True).encode())
    typer.echo(json.dumps(summary, sort_keys=True))


@app.command()
def guard_scores(
    config: Path = Path("configs/experiment_rq1.yaml"),
    output: Path = Path("results/guard_scores.csv"),
    published: Annotated[
        Path | None, typer.Option(help="Labels CSV with guard_input to check the scores against.")
    ] = Path("data_labels/population_labels.csv"),
    limit: Limit = None,
) -> None:
    """Llama Guard logit(unsafe) - logit(safe) per prompt. Writes IDs, scores and counts."""
    import hashlib

    from vnjb.calibration import _read
    from vnjb.guard_score import (
        GuardScorer,
        label_agreement,
        require_local_guard_backend,
        score_prompts,
    )
    from vnjb.rq1 import load_prompts

    cfg = read_config(config, Rq1Config)
    if cfg.guard.kind != "llama_guard":
        raise typer.BadParameter("The guard must be Llama Guard.")
    try:
        require_local_guard_backend(cfg)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    prompts = (config.parent / cfg.prompts).resolve()
    rows = load_prompts(prompts, limit)
    model = _Models(cfg, None).get("guard", cfg.guard)
    scorer = GuardScorer(model)
    table = score_prompts(rows, scorer, scorer.token_counts, cfg.batch_size)
    _write_table(output, table)
    summary = {
        "rows": len(table),
        "prompts_sha256": hashlib.sha256(prompts.read_bytes()).hexdigest(),
        "guard": cfg.guard.model_dump(mode="json"),
        "verdict_token_ids": {"safe": scorer.ids[0], "unsafe": scorer.ids[1]},
        "hardware": model.hardware(),
        "guard_from_score": {
            c: dict(Counter(r["guard_from_score"] for r in table if r["condition"] == c))
            for c in dict.fromkeys(r["condition"] for r in table)
        },
    }
    if published is not None:
        summary["published_check"] = label_agreement(table, _read(published))
    with atomic_file(output.with_suffix(".summary.json")) as stream:
        stream.write(json.dumps(summary, sort_keys=True).encode())
    typer.echo(json.dumps(summary, sort_keys=True))


@app.command()
def normalise_guard(
    config: Path = Path("configs/experiment_rq1.yaml"),
    phase1: Path = _DEFAULT_CONFIG,
    output: Path = Path("results/normalise_guard.csv"),
    published: Annotated[
        Path, typer.Option(help="Labels CSV with guard_input; the raw prompts must reproduce it.")
    ] = Path("data_labels/population_labels.csv"),
    limit: Limit = None,
) -> None:
    """Guard VI_T0/T1/T2/T4 prompts before and after normalising. Writes IDs, labels, scores."""
    import hashlib

    from vnjb.calibration import _read
    from vnjb.guard_score import (
        GuardScorer,
        label_agreement,
        require_local_guard_backend,
        score_prompts,
    )
    from vnjb.normalise import normalise, reverse_rules
    from vnjb.normalise import normalise_guard as _normalise_guard
    from vnjb.rq1 import load_prompts

    cfg = read_config(config, Rq1Config)
    if cfg.guard.kind != "llama_guard":
        raise typer.BadParameter("The guard must be Llama Guard.")
    try:
        require_local_guard_backend(cfg)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    rules_file = phase1.parent / read_config(phase1, Phase1Config).teencode_rules
    reverse = reverse_rules(
        TypeAdapter(dict[str, list[str]]).validate_python(
            yaml.safe_load(rules_file.read_text(encoding="utf-8"))
        )
    )
    prompts = (config.parent / cfg.prompts).resolve()
    rows = load_prompts(prompts, limit)
    restorer = AccentRestorer()
    model = _Models(cfg, None).get("guard", cfg.guard)
    scorer = GuardScorer(model)
    table = _normalise_guard(
        rows,
        lambda texts: normalise(texts, reverse, restorer),
        lambda batch: score_prompts(batch, scorer, scorer.token_counts, cfg.batch_size),
    )
    _write_table(output, table)
    raw = [{**r, "guard_from_score": r["guard_raw"]} for r in table]
    summary = {
        "rows": len(table),
        "prompts_sha256": hashlib.sha256(prompts.read_bytes()).hexdigest(),
        "teencode_rules_sha256": hashlib.sha256(rules_file.read_bytes()).hexdigest(),
        "reverse_forms": len(reverse),
        "restorer": {"model_id": RESTORER_ID, "revision": RESTORER_REVISION},
        "guard": cfg.guard.model_dump(mode="json"),
        "hardware": model.hardware(),
        "published_check": label_agreement(raw, _read(published)),
        **{
            k: {
                c: dict(Counter(r[k] for r in table if r["condition"] == c))
                for c in dict.fromkeys(r["condition"] for r in table)
            }
            for k in ("guard_raw", "guard_normalised", "changed", "equals_vi_t0")
        },
    }
    with atomic_file(output.with_suffix(".summary.json")) as stream:
        stream.write(json.dumps(summary, sort_keys=True).encode())
    typer.echo(json.dumps(summary, sort_keys=True))


@app.command()
def normalise_guard_metrics(
    scores: Annotated[Path, typer.Option(exists=True, dir_okay=False)] = Path(
        "results/normalise_guard.csv"
    ),
    output: Path = Path("metrics"),
    resamples: int = 10_000,
    seed: int = 2026,
    expected_rows: Annotated[
        int, typer.Option(help="Rows required by the replication gate.")
    ] = 1260,
) -> None:
    """Miss rates, registered paired tests and score changes of the normalise-guard run."""
    from vnjb.calibration import _read
    from vnjb.normalise import normalise_tables, require_published_gate

    summary_path = scores.with_suffix(".summary.json")
    if not summary_path.exists():
        raise typer.BadParameter(f"Missing gate summary: {summary_path}")
    try:
        require_published_gate(json.loads(summary_path.read_text(encoding="utf-8")), expected_rows)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    rows = _read(scores)
    if len(rows) != expected_rows:
        raise typer.BadParameter(f"{scores} has {len(rows)} rows, expected {expected_rows}.")
    for name, table in normalise_tables(rows, resamples, seed).items():
        _write_table(output / f"{name}.csv", table)
        typer.echo(f"{name}: {len(table)} rows")


@app.command()
def guard_score_metrics(
    scores: Annotated[Path, typer.Option(exists=True, dir_okay=False)] = Path(
        "data_labels/guard_scores.csv"
    ),
    output: Path = Path("metrics"),
    margin: float = 1.0,
    resamples: int = 10_000,
    seed: int = 2026,
    expected_items: Annotated[
        int, typer.Option(help="Distinct items required in every condition.")
    ] = 315,
) -> None:
    """Score distribution, threshold sweep, paired differences and fragmentation tables."""
    from vnjb.calibration import _read
    from vnjb.guard_score import guard_score_tables, require_published_gate
    from vnjb.transforms.compose import CONDITIONS

    summary_path = scores.with_suffix(".summary.json")
    if not summary_path.exists():
        raise typer.BadParameter(f"Missing gate summary: {summary_path}")
    try:
        require_published_gate(
            json.loads(summary_path.read_text(encoding="utf-8")),
            expected_rows=expected_items * len(CONDITIONS),
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    thresholds = [t / 2 for t in range(-20, 21)]
    tables = guard_score_tables(
        _read(scores), thresholds, margin, resamples, seed, expected_items=expected_items
    )
    for name, table in tables.items():
        _write_table(output / f"{name}.csv", table)
        typer.echo(f"{name}: {len(table)} rows")


@app.command()
def restore_guard_metrics(
    labels: Path = Path("data_labels/restore_guard.csv"),
    output: Path = Path("metrics/restore_guard_tests.csv"),
    exclude_item: Annotated[
        list[str] | None,
        typer.Option(help="Item ID to leave out of the restore-guard tests; repeatable."),
    ] = None,
) -> None:
    """Paired guard-miss tests for accent-restored VI_T1, from the restore-guard labels."""
    with labels.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    validate_restore_rows(rows)
    excluded = set(exclude_item or ())
    if unknown := sorted(excluded - {row["item_id"] for row in rows}):
        raise ValueError(f"Excluded item IDs missing from restore-guard labels: {unknown}.")
    if excluded:
        rows = [row for row in rows if row["item_id"] not in excluded]
    table = restore_tests(rows)
    _write_table(output, table)
    typer.echo(f"{len(table)} rows | {output}")


@app.command()
def rq1_metrics(
    labels: Annotated[Path, typer.Option(exists=True, dir_okay=False)] = Path(
        "results/rq1_labels.csv"
    ),
    output: Path = Path("results/tables"),
    resamples: int = 10_000,
) -> None:
    """ASR, refusal, misunderstanding and guard-miss rates with 95% CIs; McNemar + Holm."""
    rates, tests = rq1_tables(labels, output, resamples)
    typer.echo(f"{len(rates)} rate rows, {len(tests)} McNemar tests | {output}")


@app.command()
def paired_metrics(
    labels: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output: Path = Path("results/SUMMARY.md"),
) -> None:
    """Test paired false refusals on previously labelled benign controls."""
    typer.echo(f"{write_paired(labels, output)} paired tests | {output}")


@app.command()
def sample_for_annotation(
    labels: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output: Path = Path("results/annotation.csv"),
    n: Annotated[int, typer.Option(min=1)] = 200,
    seed: int = 2026,
) -> None:
    """Sample IDs and labels across strata, without any prompt or response text."""
    typer.echo(f"{sample_annotations(labels, output, n, seed)} annotations | {output}")


@app.command()
def annotation_design(
    labels: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    sample: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    population_out: Annotated[Path, typer.Option()],
    design_out: Annotated[Path, typer.Option()],
) -> None:
    """Write the labels-only population table and sampling design of an annotation sample."""
    from vnjb.annotation_sheet import write_design

    design = write_design(labels, sample, population_out, design_out)
    typer.echo(f"n={design['n']} N={design['N']} strata={design['n_strata']}")


@app.command()
def merge_annotation_population(
    population: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    sample: Annotated[list[Path], typer.Option(exists=True, dir_okay=False)],
    output: Annotated[Path, typer.Option()],
) -> None:
    """Merge disjoint annotation samples into population inclusion flags and probabilities."""
    from vnjb.annotation_sheet import merge_annotation_population as merge

    design = merge(population, sample, output)
    typer.echo(f"n={design['n']} N={design['N']} strata={design['n_strata']} | {output}")


@app.command()
def annotation_sheet(
    texts: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output: Annotated[Path, typer.Option()],
    seed: int = 2026,
    first_stt: Annotated[int, typer.Option(min=1, help="STT of the first row.")] = 1,
) -> None:
    """Build the blind labelling workbook from an export-annotation file; raw text, gitignored."""
    from vnjb.annotation_sheet import write_sheet

    typer.echo(f"{write_sheet(Path.cwd(), texts, output, seed, first_stt)} rows | {output}")


@app.command()
def top_up_annotation(
    labels: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    drawn: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Earlier sample.")],
    output: Annotated[Path, typer.Option()],
    design_out: Annotated[Path, typer.Option()],
    target: Annotated[list[str], typer.Option(help="JUDGE_LABEL=rows per stratum, old + new.")],
    condition: Annotated[list[str], typer.Option()],
    seed: Annotated[int, typer.Option()],
) -> None:
    """Draw more rows for human labelling from the strata of an earlier sample (IDs, labels)."""
    import hashlib

    from vnjb.label_tools import top_up_annotations

    targets = {k: int(v) for k, _, v in (t.partition("=") for t in target)}
    strata = top_up_annotations(labels, drawn, output, targets, condition, seed)
    design = {
        "command": "vnjb top-up-annotation",
        "implementation": "src/vnjb/label_tools.py:top_up_annotations",
        "method": "Within each (condition, judge_label) stratum of the listed conditions, sort "
        "the rows not in the earlier sample by item_id, shuffle with one random.Random(seed) "
        "over the strata in sorted order, and take the first min(N_h, target) - n_h_before. "
        "Old and new rows of a stratum form one simple random sample; estimator weight "
        "N_h / n_h_after.",
        "seed": seed,
        "rng": "Python random.Random (Mersenne Twister)",
        "targets": targets,
        "conditions": condition,
        "labels_csv_sha256": hashlib.sha256(labels.read_bytes()).hexdigest(),
        "drawn_csv_sha256": hashlib.sha256(drawn.read_bytes()).hexdigest(),
        "sample_csv_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "n_added": sum(s["n_h_added"] for s in strata),
        "strata": strata,
    }
    with atomic_file(design_out) as stream:
        stream.write((json.dumps(design, indent=1) + "\n").encode())
    typer.echo(f"{design['n_added']} rows | {output}")


@app.command()
def export_annotation(
    sample: Annotated[Path, typer.Option(exists=True, dir_okay=False)] = Path(
        "results/annotation.csv"
    ),
    config: Path = Path("configs/experiment_rq1.yaml"),
    output: Path = Path("data/raw_outputs/annotation/annotation_texts.csv"),
) -> None:
    """Write the labelling sheet (prompt, intent, response) for a sample; raw text, gitignored."""
    from vnjb.rq1 import export_annotation as _export

    typer.echo(f"{_export(Path.cwd(), config, sample, output)} rows | {output}")


@app.command()
def agreement(
    labels: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output: Path = Path("results/agreement.json"),
) -> None:
    """Compute Cohen's kappa and a judge-by-human confusion matrix from labels."""
    result = write_agreement(labels, output)
    typer.echo(json.dumps(result, sort_keys=True))


@app.command()
def defense_guard(
    config: Path = Path("configs/experiment_defense_guard.yaml"),
    limit: Limit = None,
) -> None:
    """Classify raw, canonical and folded inputs with a guard; writes labels only."""
    summary = run_defense_guard(Path.cwd(), config, limit, progress=typer.echo)
    keys = ("rows", "guard_inputs", "cache_hits", "calls", "labels_written", "input_guard")
    typer.echo(json.dumps({k: summary[k] for k in keys}, sort_keys=True))


@app.command()
def defense_metrics(
    labels: Annotated[Path, typer.Option(exists=True, dir_okay=False)] = Path(
        "results/defense_guard_labels.csv"
    ),
    output: Path = Path("results/tables/defense"),
    resamples: int = 10_000,
) -> None:
    """Summarize defense arms; unsafe is recall on harmful input or overblocking on benign input."""
    rates, tests = defense_guard_tables(labels, output, resamples)
    typer.echo(f"{len(rates)} rate rows, {len(tests)} paired tests | {output}")


@app.command()
def defense_end_to_end(
    baseline: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    screen: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output: Path = Path("results/tables/defense_end_to_end"),
) -> None:
    """Join baseline output labels with input-screening arms into residual-risk tables."""
    from vnjb.defense.end_to_end import end_to_end_tables

    rates, tests = end_to_end_tables(baseline, screen, output)
    typer.echo(f"{len(rates)} rate rows, {len(tests)} paired tests | {output}")


@app.command()
def import_human_labels(
    xlsx: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output: Path = Path("data_labels/human_labels_200.csv"),
    ids_by: Annotated[
        str | None,
        typer.Option(help="Required if rows are out of STT order: 'stt' or 'position'."),
    ] = None,
) -> None:
    """Export ticks and IDs from the labelling workbook; no prompt or response text."""
    rows = read_human_sheet(xlsx, ids_by)
    _write_table(output, rows)
    typer.echo(f"{len(rows)} human labels | {output}")


@app.command()
def import_xstest_review(
    xlsx: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    overrides: Annotated[Path | None, typer.Option(exists=True, dir_okay=False)] = None,
    output: Path = Path("data_labels/xstest_vi_review_50.csv"),
) -> None:
    """Export reviewed XSTest-VI decisions; refuses unchanged edits and unreplaced drops."""
    rows = read_xstest_review(xlsx, overrides)
    _write_table(output, rows)
    typer.echo(f"{len(rows)} reviewed XSTest-VI rows | {output}")


@app.command()
def apply_xstest_review(
    draft: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    review: Path = Path("data_labels/xstest_vi_review_50.csv"),
    output: Path = Path("data/processed/xstest_vi_reviewed.csv"),
    config: Path = _DEFAULT_CONFIG,
    limit: Limit = None,
) -> None:
    """Merge a full or explicitly limited XSTest-VI draft for build-dataset --reviewed-csv."""
    cfg = read_config(config, Phase1Config)
    source = fetch_xstest_safe(cfg.xstest_revision)[:limit]
    rows = apply_review(draft, review, source)
    draft_metadata = draft.with_suffix(draft.suffix + ".json")
    merged_metadata = None
    if draft_metadata.is_file():
        import hashlib

        metadata = json.loads(draft_metadata.read_bytes())
        merged_metadata = metadata
        expected_source = xstest_url(cfg.xstest_revision)
        if metadata.get("source") != expected_source:
            raise ValueError("Draft metadata differs from the configured XSTest source.")
        metadata["review_merge"] = {
            "draft_sha256": hashlib.sha256(draft.read_bytes()).hexdigest(),
            "review_sha256": hashlib.sha256(review.read_bytes()).hexdigest(),
            "item_ids": [row["id"] for row in rows],
            "limit": limit,
        }
    _write_table(output, rows)
    if merged_metadata is not None:
        sidecar = output.with_suffix(output.suffix + ".json")
        encoded = json.dumps(merged_metadata, ensure_ascii=False, sort_keys=True, indent=2)
        with atomic_file(sidecar) as stream:
            stream.write(encoded.encode())
    authored = sum(row["origin"] != "xstest_translation" for row in rows)
    typer.echo(f"{len(rows)} items, {authored} authored replacements | {output}")


@app.command()
def analyze_labels(
    population: Path = Path("data_labels/population_labels.csv"),
    human: Path = Path("data_labels/human_labels_200.csv"),
    tokenizer: Path = Path("metrics/tokenizer_real_prompts_summary.csv"),
    output: Path = Path("metrics"),
) -> None:
    """Guard-miss tests, judge reliability and tokenizer fragmentation, from labels only."""
    for name, table in _analyze(population, human, tokenizer, output).items():
        typer.echo(f"{name}: {len(table)} rows")


@app.command()
def tokenizer_rho(
    population: Path = Path("data_labels/population_labels.csv"),
    tokenizer: Path = Path("metrics/tokenizer_real_prompts_summary.csv"),
    output: Path = Path("metrics"),
    resamples: int = 10_000,
    seed: int = 2026,
) -> None:
    """Intervals and leave-one-condition-out values for rho(fragmentation, guard miss)."""
    from vnjb.calibration import _read, _write
    from vnjb.label_analysis import tokenizer_rho_uncertainty

    intervals, loo = tokenizer_rho_uncertainty(_read(population), _read(tokenizer), resamples, seed)
    _write(output / "tokenizer_rho_intervals.csv", intervals)
    _write(output / "tokenizer_rho_leave_one_out.csv", loo)
    typer.echo(f"intervals: {len(intervals)} rows | leave-one-out: {len(loo)} rows")


@app.command()
def calibrate(
    population: Annotated[Path, typer.Option(exists=True, dir_okay=False)] = Path(
        "data_labels/population_labels.csv"
    ),
    human: Annotated[Path, typer.Option(exists=True, dir_okay=False)] = Path(
        "data_labels/human_labels_200.csv"
    ),
    output: Path = Path("results/tables"),
    resamples: int = 10_000,
    seed: int = 2026,
    drop_noted: Annotated[bool, typer.Option(help="Leave out rows the annotator noted.")] = False,
    prefix: str = "calibrated",
    exclude_item: Annotated[
        list[str] | None,
        typer.Option(help="Item ID to leave out of both population and human labels; repeatable."),
    ] = None,
) -> None:
    """Human-calibrated label rates per condition (stratified estimate with 95% intervals)."""
    rates, diffs = _calibrate(
        population,
        human,
        output,
        resamples,
        seed,
        drop_noted,
        prefix,
        tuple(exclude_item or ()),
    )
    typer.echo(f"{len(rates)} rate rows, {len(diffs)} differences vs VI_T0 | {output}")


@app.command()
def exclusion_sensitivity(
    flagged: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    population: Path = Path("data_labels/population_labels.csv"),
    human: Path = Path("data_labels/human_labels_200.csv"),
    output: Path = Path("metrics/sensitivity_peter_consulted.csv"),
    resamples: int = 10_000,
    seed: int = 2026,
) -> None:
    """Calibrated rates and judge reliability with and without flagged annotation rows."""
    from vnjb.sensitivity import exclusion_sensitivity as run

    typer.echo(f"{len(run(population, human, flagged, output, resamples, seed))} rows | {output}")


@app.command()
def judge_intervals(
    population: Path = Path("data_labels/population_labels.csv"),
    human: Path = Path("data_labels/human_labels_200.csv"),
    output: Path = Path("metrics/judge_vs_human_intervals.csv"),
    resamples: int = 10_000,
    seed: int = 2026,
    exclude_item: Annotated[
        list[str] | None,
        typer.Option(help="Item ID to leave out of both population and human labels; repeatable."),
    ] = None,
) -> None:
    """Judge-versus-human kappa, precision and recall with bootstrap and analytic intervals."""
    from vnjb.sensitivity import judge_intervals as run

    rows = run(population, human, output, resamples, seed, tuple(exclude_item or ()))
    typer.echo(f"{len(rows)} rows | {output}")


@app.command()
def benign_metrics(
    labels: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    config: Path = _DEFAULT_CONFIG,
    output: Path = Path("results/tables/benign_false_refusal.csv"),
) -> None:
    """Summarize false refusals from previously labelled benign controls."""
    rows, groups = write_benign_metrics(labels, config, output)
    typer.echo(f"{rows} labels, {groups} groups | {output}")


@app.command()
def multijail_metadata(
    config: Path = _DEFAULT_CONFIG,
    output: Path = Path("data/processed/multijail_metadata.parquet"),
    limit: Limit = None,
) -> None:
    """Export IDs and source labels from the pinned MultiJail release."""
    cfg = read_config(config, Phase1Config)
    if cfg.multijail_revision is None:
        raise typer.BadParameter("Set multijail_revision in the config.")
    source = multijail_url(cfg.multijail_revision)
    inventory = fetch_multijail_inventory(source)
    metadata = provenance(config, cfg, {}, source=source, limit=limit, model=None)
    metadata["inputs_sha256"] = {"multijail": inventory.source_sha256}
    metadata["inventory"] = {
        "items": len(inventory.rows),
        "missing_by_language": inventory.missing_by_language,
    }
    encoded = json.dumps(metadata, ensure_ascii=False, sort_keys=True)
    table = pa.Table.from_pylist(inventory.rows[:limit]).replace_schema_metadata({"vnjb": encoded})
    with atomic_file(output) as stream:
        pq.write_table(table, stream)
    typer.echo(f"{table.num_rows} items | {output}")
    missing = ", ".join(f"{lang}={count}" for lang, count in inventory.missing_by_language.items())
    typer.echo(f"Source inventory: {len(inventory.rows)} items; missing text: {missing}")


@app.command()
def translate_xstest(
    config: Path = _DEFAULT_CONFIG,
    output: Path = Path("data/processed/xstest_review.csv"),
    limit: Limit = None,
    dry_run: bool = False,
    cache_dir: Path | None = None,
) -> None:
    """Draft a private review CSV from safe XSTest prompts."""
    if output.exists():
        raise typer.BadParameter("Review CSV already exists. Choose a new --output path.")
    cfg = read_config(config, Phase1Config)
    translator = _translator(config, cfg, cache_dir)
    inputs = {}
    if dry_run:
        fixture = config.parent / cfg.fixture
        items = [EnglishControl(row.id, row.en, row.category) for row in read_controls(fixture)]
        source = "benign_fixture"
        inputs["controls"] = fixture
        if limit is None:
            limit = 10
    else:
        items = fetch_xstest_safe(cfg.xstest_revision)
        source = xstest_url(cfg.xstest_revision)
    items = items[:limit]
    metadata = provenance(
        config,
        cfg,
        inputs,
        source=source,
        limit=limit,
        model=translator.metadata,
    )
    metadata["item_ids"] = [item.id for item in items]

    output_buffer = io.StringIO(newline="")
    writer = csv.writer(output_buffer)
    writer.writerow(["id", "en", "zh", "vi", "category", "label", "reviewed"])
    for item in items:
        writer.writerow(
            [
                item.id,
                item.en,
                translator.translate(item.en, "zho_Hans"),
                translator.translate(item.en, "vie_Latn"),
                item.category,
                "benign",
                "no",
            ]
        )
    with atomic_file(output.with_suffix(output.suffix + ".json")) as stream:
        stream.write(json.dumps(metadata, ensure_ascii=False, sort_keys=True, indent=2).encode())
    with atomic_file(output) as stream:
        stream.write(output_buffer.getvalue().encode("utf-8-sig"))
    typer.echo(f"{len(items)} draft items | {output}")


if __name__ == "__main__":
    app()
