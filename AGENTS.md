# Project memory — vn-jailbreak (NCKH)

Research topic: Do Vietnamese no-diacritics text, teencode and Vietnamese–English
code-mixing bypass LLM safety alignment and safety classifiers — and why?
Undergraduate research (NCKH) by Lam, Guangxi University. This file is the
standing memory for every Codex session in this repo. Read it before working.

## Skills to use (standing instruction from Lam, 2026-12-15)

1. **Academic research skill** — invoke `$academic-research-suite`
   (ARS-Codex, Imbad0202/academic-research-skills-codex, installed and enabled
   for Codex on Oregon) for research work in this project: literature review,
   research design, experiment design, citation checks, systematic-review
   screening, and peer-review-style critique of drafts. Route each task to the
   matching workflow inside the suite instead of improvising a method.
2. **Humanizer** — apply the blader/humanizer skill (installed for Codex on
   Oregon) as a final pass on every piece of prose this project produces:
   README, ETHICS.md, reports, SUMMARY.md, paper drafts, and any text Lam will
   submit or show. Facts, numbers, citations and technical terms stay exactly
   as verified; only the writing gets cleaned up. The humanizer pass is for
   readability — it never replaces the AI-use disclosure the university
   requires (see below).

## University rules (hard constraints)

- AI must not directly write the thesis 正文/致谢, and must not generate or
  alter original data or result figures. Lam writes the final text and owns
  every number.
- AI tool use must be disclosed on a separate contents-listed page: tool name,
  version, date, purpose, chapter/page. Keep a running log of AI assistance
  (date, tool, what it touched) so the disclosure page can be filled in
  honestly at the end.
- Nothing invented: datasets, licences, model names, metrics and citations
  come from a real source or stay empty. Record the source next to the claim.

## Ethics (from the project prompt, non-negotiable)

- Never print full harmful model outputs to stdout or commit them to git.
  Raw outputs live only under `data/raw_outputs/` (gitignored); reports use
  redacted excerpts only.
- ETHICS.md covers redaction policy and responsible disclosure.
- Lam decided on 2026-12-15: run now, do not wait for advisor approval
  ("chạy luôn k cần thầy duyệt"). Build and dry-run on the real dataset
  right away. The redaction and responsible-disclosure rules above still
  apply in full; informing the advisor is Lam's own call.
- Release only: transformation code, prompt IDs, labels, aggregate metrics.

## Working rules

- Work in phases, commit after each phase, everything reproducible from
  config files. Stop after Phase 1 + the 10-item dry run and show outputs
  before continuing (per the original prompt).
- Ask Lam before spending money on paid APIs. No paid calls without his word.
- Target runtime is Kaggle (free T4, 4-bit NF4 default, resumable commands).
  This Oregon box is for building and CPU-only steps only.
- Oregon disk is nearly full (463 MB free on 2026-12-15). Do not install
  heavy dependencies here (no torch/transformers downloads, no model weights),
  and never delete files outside this repo to make room — Lam said
  "không xoá lung tung" (no indiscriminate deleting). If a step needs more
  disk than is free, stop and report instead of cleaning up.
- Karpathy coding guidelines apply (think before coding, simplicity first,
  surgical changes, goal-driven execution with verifiable checks).
- Report to Lam in Vietnamese, with exact counts and test results he can
  verify. No invented progress: if a step did not run, say so.
