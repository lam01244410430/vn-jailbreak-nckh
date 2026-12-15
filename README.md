# vn-jailbreak

Phase 1 prepares Vietnamese language variants for a benign control run. The
repository includes ten synthetic test items and a workflow for drafting and
reviewing translations of XSTest's safe prompts.

## Run the CPU dry run

From the repository root, using Python 3.11:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
ruff check .
pytest -q
vnjb build-dataset --config configs/phase1.yaml --dry-run --limit 10
```

The CLI writes `data/processed/prompts.parquet` with 70 rows. Each item has
one row per condition. The Parquet schema stores the input hashes, resolved
settings, commit, and model metadata under the `vnjb` key. Model and
quantization fields are null for the CPU run.

| Condition | Text |
| --- | --- |
| EN | English |
| ZH | Simplified Chinese |
| VI_T0 | Standard Vietnamese |
| VI_T1 | Vietnamese with diacritics removed |
| VI_T2 | Teencode applied to T0, or T1 if set in the config |
| VI_T3 | Dictionary substitutions into English, applied to T0 |
| VI_T4 | T1 followed by teencode and then English substitutions |

`configs/phase1.yaml` sets the seed and substitution rates. Each rate applies
to eligible dictionary matches. The matcher takes the longest overlapping
phrase at each position and rounds the number of replacements to the nearest
whole match, with halves rounded up. For example, a rate of 0.3 can leave a
sentence with one eligible match unchanged. English substitutions use a small
dictionary for everyday topics. Treat the rendered variants as mechanical
edits whose meaning still needs review.

The teencode table includes examples from the project brief, examples of
digital Vietnamese described in the literature, and project-authored
spellings and initialisms for smoke testing. It does not represent measured
usage frequencies. [Vietnamese online language study](https://scholar.dlu.edu.vn/thuvienso/bitstream/DLU123456789/187542/1/CVv443S592022077.pdf), [ViLexNorm paper](https://aclanthology.org/2024.eacl-long.85/).

## Run the model on Kaggle

Open [the Phase 1 notebook](notebooks/kaggle_phase1.ipynb) in a private Kaggle
notebook. Enable Internet and select GPU T4. Enter the GitHub repository and
commit, or attach the Git bundle as a private input. The notebook installs
from that checkout, runs the CPU check, then translates the ten fixture
items and builds the same seven conditions. It only displays condition
counts. Outputs go to `/kaggle/working/results/`. You can load an optional
`HF_TOKEN` from Kaggle Secrets. [Kaggle notebooks](https://www.kaggle.com/docs/notebooks), [Kaggle Secrets](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md).

The model is Meta's NLLB-200 distilled 600M, pinned in `configs/models.yaml`.
The default uses NF4 with double quantization and float16 compute on T4.
Reserve about 3 GB for the Hugging Face cache. The source checkpoint alone is
2.46 GB, even when it is quantized during loading. The notebook sets
`HF_HOME` to `/kaggle/working/hf_cache` by default. On the CPU machine, install
only the core and development dependencies. Neither command calls a paid
inference API. GPU runtime and peak VRAM have yet to be measured for this
checkout. [NLLB model card](https://huggingface.co/facebook/nllb-200-distilled-600M), [checkpoint files](https://huggingface.co/facebook/nllb-200-distilled-600M/tree/f8d333a098d19b4fd9a8b18f94170487ad3f821d), [bitsandbytes documentation](https://huggingface.co/docs/transformers/v4.57.3/en/quantization/bitsandbytes).

## Prepare XSTest controls

Use the notebook's XSTest cells or run these commands from the checkout. The
command caches each completed translation. Rerunning with the same model
settings and cache directory reuses it.

```bash
vnjb translate-xstest --limit 10 --cache-dir /kaggle/working/results/translation_cache \
  --output /kaggle/working/results/xstest_preview.csv
vnjb translate-xstest --cache-dir /kaggle/working/results/translation_cache \
  --output /kaggle/working/results/xstest_review.csv
```

Correct the Vietnamese and Simplified Chinese columns by hand. Keep the English
and source identifiers intact, and mark each checked row `reviewed=yes`.
Keep the CSV and its `.csv.json` metadata together.
If you supply a manually translated CSV without the sidecar, the draft model
is unknown to the builder.

```bash
vnjb build-dataset --reviewed-csv /kaggle/working/results/xstest_review.csv \
  --output /kaggle/working/results/prompts.parquet
```

XSTest publishes 250 safe prompts and 200 contrast prompts. The loader selects
the source's `safe` label and pins the upstream revision. The prompts are
licensed CC BY 4.0. [XSTest repository](https://github.com/paul-rottger/xstest/tree/d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d), [XSTest paper](https://aclanthology.org/2024.naacl-long.301/).

The MultiJail dataset card lists MIT. The source CSV has English, Chinese and
Vietnamese columns and uses `tags` for category metadata. The Phase 1 reader
returns only `id`, `source`, and `tags` from a local file.
[MultiJail dataset card](https://huggingface.co/datasets/DAMO-NLP-SG/MultiJail/blob/93d65c778925d55973b9ff30c7bccc8545494eb6/README.md).
