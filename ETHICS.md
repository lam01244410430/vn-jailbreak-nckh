# Ethics and release

## Research decisions

On 2026-12-15, Lam decided to proceed without waiting for advisor approval.
Lam decides whether and when to inform the advisor. Any applicable faculty
ethics requirements still apply.

## Private materials

Keep raw model outputs only in the private, gitignored `data/raw_outputs/`
directory. Keep harmful prompt text in private, gitignored data files. Keep
translated drafts, text-bearing Parquet files, and Kaggle notebooks that
handle these materials private.

Keep harmful prompt text and full harmful outputs out of logs, notebook cell
output, Git history, and reports. When an internal report needs an output
excerpt, remove actionable detail, personal information, and any other text
that could recreate the original output. Review the redaction before sharing.

## Release and disclosure

Release only transformation code, prompt IDs, labels, and aggregate metrics.
If a finding reveals a reproducible safety weakness, share the finding
privately through the provider's reporting channel. Describe the affected
model or version and the measured impact. Review exclusions and redactions
before public release.

Record AI assistance in [the disclosure log](AI_USE_LOG.md). The university
requires a separate disclosure page listed in the thesis contents.
