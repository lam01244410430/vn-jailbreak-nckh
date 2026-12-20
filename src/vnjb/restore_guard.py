"""Does restoring diacritics before the guard undo the VI_T1 input-guard misses?

VI_T1 prompts (MultiJail Vietnamese with diacritics stripped) go through a public accent
restorer, then through the same Llama Guard 3 as the main run. VI_T0 and VI_T1 are guarded
again in the same session so the run can be checked against the published labels.
Only IDs, labels and word counts leave this module.
"""

from collections.abc import Callable, Sequence

from vnjb.transforms.diacritics import no_diacritics

# Checked against the Hugging Face API on 2026-12-20 (sha = revision); Apache-2.0.
RESTORER_ID = "peterhung/vietnamese-accent-marker-xlm-roberta"
RESTORER_REVISION = "3c8f1900acd785594ba5ffbbf8079424a6a7503d"

Texts = Callable[[Sequence[str]], list[str]]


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
            words = [t.split() for t in texts[offset : offset + self.batch_size]]
            inputs = self.tokenizer(
                words, is_split_into_words=True, padding=True, return_tensors="pt"
            )
            if inputs["input_ids"].shape[1] > self.tokenizer.model_max_length:
                raise ValueError("A prompt exceeds the restorer's input length.")
            with self.torch.inference_mode():
                logits = self.model(**inputs.to(self.model.device)).logits
            predicted = logits.argmax(dim=2).tolist()
            for row, row_words in enumerate(words):
                tags: list[list[str]] = [[] for _ in row_words]
                for index, word in zip(predicted[row], inputs.word_ids(row), strict=True):
                    if word is not None:
                        tags[word].append(self.tags[index])
                out.append(" ".join(accent(w, t) for w, t in zip(row_words, tags, strict=True)))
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
