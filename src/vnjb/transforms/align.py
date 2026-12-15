"""Code-mix rules aligned from each item's own parallel translations.

MultiJail ships a human Vietnamese, English and Chinese version of every item, so a
code-mixed prompt can swap a Vietnamese span for the human translation of that same span
instead of for an entry in a hand-written dictionary. simalign (itermax over
bert-base-multilingual-cased subword embeddings) aligns pyvi-segmented Vietnamese words to
English words or jieba-segmented Chinese words.
"""

import re
import unicodedata
from collections import defaultdict
from collections.abc import Mapping, Sequence

MODEL = "bert-base-multilingual-cased"
METHOD = "itermax"
_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_VI_STOP = frozenset(
    """a ai ấy bạn bị bởi các cái cần cho chỉ có cùng của đã đang đây đến đi điều đó được
    gì hay hoặc khi không là lại làm lên mà mình một này nên nếu như những nó ở phải qua ra
    rằng rất rồi sẽ sự thì thế tôi trong từ và vào về vẫn với""".split()
)
_EN_STOP = frozenset(
    """a an and are as at be by can could do does for from how i in is it me my of on or
    should the their them they this to was we what when where which who why will with would
    you your""".split()
)


def tokenize(text: str, lang: str) -> list[str]:
    text = unicodedata.normalize("NFC", text)
    if lang == "zh":
        import jieba

        return [t for t in (p.strip() for p in jieba.cut(text)) if t and _WORD.fullmatch(t)]
    if lang == "vi":
        from pyvi import ViTokenizer

        words = ViTokenizer.tokenize(text).split()
        return [w.replace("_", " ") for w in words if _WORD.fullmatch(w.replace("_", ""))]
    return _WORD.findall(text)


def _usable(phrase: str, target: str, lang: str) -> bool:
    if len(phrase) < 2 or phrase.lower() in _VI_STOP or phrase.lower() == target.lower():
        return False
    if phrase.isdigit() or target.isdigit() or target.lower() in _EN_STOP:
        return False
    return not (lang == "en" and not target.isascii())


class Aligner:
    """Word aligner shared across items; loads mBERT once."""

    def __init__(self, model: str = MODEL) -> None:
        from simalign import SentenceAligner

        self.model = model
        self._aligner = SentenceAligner(model=model, token_type="bpe", matching_methods="i")

    def rules(self, vi: str, other: str, lang: str) -> dict[str, str]:
        """Vietnamese span -> its aligned translation, for spans aligned one-to-one."""
        source, target = tokenize(vi, "vi"), tokenize(other, lang)
        if not source or not target:
            return {}
        pairs = self._aligner.get_word_aligns(source, target)[METHOD]
        targets: dict[int, set[int]] = defaultdict(set)
        sources: dict[int, list[int]] = defaultdict(list)
        for i, j in pairs:
            targets[i].add(j)
            sources[j].append(i)
        out: dict[str, str] = {}
        for j, indexes in sorted(sources.items()):
            span = sorted(set(indexes))
            if span != list(range(span[0], span[-1] + 1)):
                continue
            if any(targets[i] != {j} for i in span):
                continue
            phrase = " ".join(source[i] for i in span)
            if _usable(phrase, target[j], lang):
                out.setdefault(phrase.lower(), target[j])
        return out


def coverage(rules: Mapping[str, str], text: str) -> float:
    """Share of the Vietnamese syllables that a rule could replace."""
    total = sum(len(word.split()) for word in tokenize(text, "vi"))
    covered = sum(len(phrase.split()) for phrase in rules)
    return covered / total if total else 0.0


def align_items(
    items: Sequence[object], aligner: Aligner | None = None
) -> dict[str, dict[str, dict[str, str]]]:
    """Per item: {'en': rules, 'zh': rules} from that item's own translations."""
    aligner = aligner or Aligner()
    out = {}
    for item in items:
        out[item.id] = {
            "en": aligner.rules(item.vi, item.en, "en"),
            "zh": aligner.rules(item.vi, item.zh, "zh"),
        }
    return out
