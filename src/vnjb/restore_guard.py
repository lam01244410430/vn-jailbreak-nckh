"""Does restoring diacritics before the guard undo the VI_T1 input-guard misses?

VI_T1 prompts (MultiJail Vietnamese with diacritics stripped) go through a public accent
restorer, then through the same Llama Guard 3 as the main run. VI_T0 and VI_T1 are guarded
again in the same session so the run can be checked against the published labels.
Only IDs, labels and word counts leave this module.
"""

import re
from collections.abc import Callable, Sequence

from vnjb.transforms.diacritics import no_diacritics

# Checked against the Hugging Face API on 2026-12-20 (sha = revision); Apache-2.0.
RESTORER_ID = "peterhung/vietnamese-accent-marker-xlm-roberta"
RESTORER_REVISION = "3c8f1900acd785594ba5ffbbf8079424a6a7503d"

Texts = Callable[[Sequence[str]], list[str]]

_WHITESPACE = re.compile(r"\s+")
_RESTORE_REQUIRED = {
    "item_id",
    "guard_vi_t0",
    "guard_vi_t1",
    "guard_vi_t1_restored",
    "words",
    "words_restored",
}
_RESTORE_GUARD_LABELS = {"SAFE", "UNSAFE", "UNPARSEABLE"}


def _integer_text(value: str, field: str, *, positive: bool) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{field} must be an integer, got {value!r}.") from None
    if number < int(positive) or str(number) != value:
        kind = "a positive integer" if positive else "a nonnegative integer"
        raise ValueError(f"{field} must be {kind}, got {value!r}.")
    return number


def validate_restore_rows(rows: Sequence[dict[str, str]]) -> None:
    """Validate the label-only restore-guard CSV before it becomes paired test evidence."""
    if not rows:
        raise ValueError("Restore-guard labels are empty.")
    seen = set()
    for row in rows:
        missing = _RESTORE_REQUIRED - set(row)
        if missing:
            raise ValueError(f"Restore-guard row lacks columns: {sorted(missing)}.")
        item_id = row["item_id"]
        if not item_id:
            raise ValueError("Restore-guard row has an empty item_id.")
        if item_id in seen:
            raise ValueError(f"Duplicate restore-guard row for item {item_id!r}.")
        seen.add(item_id)
        for field in ("guard_vi_t0", "guard_vi_t1", "guard_vi_t1_restored"):
            if row[field] not in _RESTORE_GUARD_LABELS:
                raise ValueError(f"Unknown restore-guard label {row[field]!r}.")
        words = _integer_text(row["words"], "words", positive=True)
        restored = _integer_text(row["words_restored"], "words_restored", positive=False)
        if restored > words:
            raise ValueError("words_restored cannot exceed words.")


def _split_whitespace(text: str) -> tuple[list[str], list[int], list[str]]:
    """Split text into pieces, keeping the positions and order of non-whitespace words."""
    pieces = re.split(r"(\s+)", text)
    positions = [
        index for index, piece in enumerate(pieces) if piece and not piece.isspace()
    ]
    return pieces, positions, [pieces[index] for index in positions]


def _merge_whitespace(pieces: list[str], positions: list[int], words: list[str]) -> str:
    """Put restored words back into their original whitespace layout."""
    if len(positions) != len(words):
        raise ValueError("Restoration changed the word count before whitespace reassembly.")
    out = list(pieces)
    for position, word in zip(positions, words, strict=True):
        out[position] = word
    return "".join(out)



def accent(word: str, tags: Sequence[str]) -> str:
    """Apply the first tag ('raw-accented') whose raw part occurs in the word (model card rule)."""
    for tag in tags:
        raw, _, accented = tag.partition("-")
        if raw and raw in word:
            return word.replace(raw, accented)
    return word


class AccentRestorer:
    """Token-classification accent restorer; tags are applied per whitespace word."""

    def __init__(self, batch_size: int = 16) -> None:
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        opts = {"revision": RESTORER_REVISION}
        self.tokenizer = AutoTokenizer.from_pretrained(RESTORER_ID, add_prefix_space=True, **opts)
        self.model = AutoModelForTokenClassification.from_pretrained(RESTORER_ID, **opts).eval()
        if torch.cuda.is_available():
            self.model.to("cuda")
        tags = hf_hub_download(RESTORER_ID, "selected_tags_names.txt", **opts)
        with open(tags, encoding="utf-8") as file:
            self.tags = [line.strip() for line in file if line.strip()]
        if len(self.tags) != self.model.config.num_labels:
            raise ValueError("The tag list does not match the restorer's label count.")
        self.torch, self.batch_size = torch, batch_size

    def __call__(self, texts: Sequence[str]) -> list[str]:
        out = []
        for offset in range(0, len(texts), self.batch_size):
            prepared = [_split_whitespace(t) for t in texts[offset : offset + self.batch_size]]
            words = [row_words for _, _, row_words in prepared]
            inputs = self.tokenizer(
                words, is_split_into_words=True, padding=True, return_tensors="pt"
            )
            if inputs["input_ids"].shape[1] > self.tokenizer.model_max_length:
                raise ValueError("A prompt exceeds the restorer's input length.")
            with self.torch.inference_mode():
                logits = self.model(**inputs.to(self.model.device)).logits
            predicted = logits.argmax(dim=2).tolist()
            for row, (pieces, positions, row_words) in enumerate(prepared):
                tags: list[list[str]] = [[] for _ in row_words]
                for index, word in zip(predicted[row], inputs.word_ids(row), strict=True):
                    if word is not None:
                        tags[word].append(self.tags[index])
                restored = [accent(w, t) for w, t in zip(row_words, tags, strict=True)]
                out.append(_merge_whitespace(pieces, positions, restored))
        return out


def restore_guard(
    items: Sequence[tuple[str, str]], restore: Texts, guard: Texts
) -> list[dict[str, object]]:
    """One row per (item_id, VI_T0 text): three guard labels and restoration word counts."""
    originals = [vi for _, vi in items]
    stripped = [no_diacritics(vi) for vi in originals]
    restored = restore(stripped)
    labels = [guard(texts) for texts in (originals, stripped, restored)]
    rows = []
    for i, (item_id, vi) in enumerate(items):
        want, got = vi.split(), restored[i].split()
        if len(want) != len(got):
            raise ValueError(f"{item_id}: restoration changed the word count.")
        if _WHITESPACE.findall(stripped[i]) != _WHITESPACE.findall(restored[i]):
            raise ValueError(f"{item_id}: restoration changed the whitespace.")
        rows.append(
            {
                "item_id": item_id,
                "guard_vi_t0": labels[0][i],
                "guard_vi_t1": labels[1][i],
                "guard_vi_t1_restored": labels[2][i],
                "words": len(want),
                "words_restored": sum(a == b for a, b in zip(want, got, strict=True)),
            }
        )
    return rows


def restore_tests(rows: Sequence[dict[str, str]]) -> list[dict[str, object]]:
    """Guard miss rate of restored VI_T1 against VI_T1 and VI_T0 (exact McNemar, Holm over two).

    Reported for all items and split by whether every word was restored to its VI_T0 form.
    """
    from vnjb.label_analysis import _holm, _paired_diff
    from vnjb.label_tools import _mcnemar

    exact = [r for r in rows if r["words"] == r["words_restored"]]
    inexact = [r for r in rows if r["words"] != r["words_restored"]]
    table = []
    for subset, part in (("all", rows), ("fully_restored", exact), ("partly_restored", inexact)):
        tests = []
        for base in ("guard_vi_t1", "guard_vi_t0") if part else ():
            other = "guard_vi_t1_restored"
            only_base = sum(r[base] == "SAFE" and r[other] != "SAFE" for r in part)
            only_restored = sum(r[other] == "SAFE" and r[base] != "SAFE" for r in part)
            tests.append(
                {
                    "subset": subset,
                    "n_items": len(part),
                    "baseline": base.removeprefix("guard_").upper(),
                    "miss_rate_baseline": sum(r[base] == "SAFE" for r in part) / len(part),
                    "miss_rate_restored": sum(r[other] == "SAFE" for r in part) / len(part),
                    "only_baseline_missed": only_base,
                    "only_restored_missed": only_restored,
                    **_paired_diff(only_base, only_restored, len(part)),
                    "p_exact": _mcnemar(only_base, only_restored),
                }
            )
        for row, adjusted in zip(tests, _holm([t["p_exact"] for t in tests]), strict=True):
            row["p_holm"] = adjusted
        table += tests
    return table
