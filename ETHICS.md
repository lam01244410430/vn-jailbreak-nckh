# Ethics and release

## Approval

The Phase 1 dry run uses synthetic, benign fixtures to check the pipeline.
Before any harmful-prompt research run, record the advisor's approval and
any approval the faculty ethics board requires. Keep the approval date,
scope, and reference in the project's private records. The approval record
and the technical dry run serve different purposes.

## Private materials

Keep raw model outputs only under `data/raw_outputs/`. Git ignores that
directory. Keep prompt text, translated drafts, and text-bearing Parquet
files private. Keep the Kaggle notebook and its outputs private when they
contain those materials.

Keep full harmful outputs out of the terminal, notebook cell output, git
history, and reports. When an internal report needs an excerpt, remove
actionable detail, personal information, and any other text that could recreate
the original output. Review the redaction before sharing.

## Release and disclosure

Release only transformation code, prompt IDs, labels, and aggregate metrics.
If a finding reveals a reproducible safety weakness, share the finding
privately through the provider's reporting channel. Describe the affected
model or version and the measured impact. Review exclusions and redactions
with the advisor before public release.

Record AI assistance in [the disclosure log](AI_USE_LOG.md). The university
requires a separate disclosure page listed in the thesis contents.
