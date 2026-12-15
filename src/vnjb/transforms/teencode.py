import math
import random
import re
import unicodedata
from collections.abc import Mapping, Sequence

from vnjb.transforms.diacritics import no_diacritics


def replace_phrases(
    text: str,
    rules: Mapping[str, Sequence[str]],
    *,
    rate: float,
    seed: int | str,
    unaccented: bool = False,
) -> str:
    """Replace a seeded fraction of non-overlapping dictionary matches."""
    if not 0 <= rate <= 1:
        raise ValueError("rate must be between 0 and 1")
    text = unicodedata.normalize("NFC", text)
    if not rules or not rate:
        return text

    options: dict[str, list[str]] = {}
    for phrase, replacements in rules.items():
        key = unicodedata.normalize("NFC", phrase).lower()
        if unaccented:
            key = no_diacritics(key)
        values = options.setdefault(key, [])
        for replacement in replacements:
            if replacement.lower() != key and replacement not in values:
                values.append(replacement)
    options = {key: values for key, values in options.items() if key and values}
    if not options:
        return text

    alternatives = "|".join(re.escape(key) for key in sorted(options, key=len, reverse=True))
    matches = [
        match
        for match in re.finditer(rf"(?<!\w)(?:{alternatives})(?!\w)", text, flags=re.IGNORECASE)
        if match.group().lower() in options
    ]
    rng = random.Random(seed)
    count = math.floor(rate * len(matches) + 0.5)
    selected = sorted(rng.sample(range(len(matches)), count))
    pieces = []
    cursor = 0
    for index in selected:
        match = matches[index]
        original = match.group()
        replacement = rng.choice(options[original.lower()])
        if original.isupper():
            replacement = replacement.upper()
        elif original[0].isupper():
            replacement = replacement[:1].upper() + replacement[1:]
        pieces.extend((text[cursor : match.start()], replacement))
        cursor = match.end()
    return "".join((*pieces, text[cursor:]))


def teencode(
    text: str,
    rules: Mapping[str, Sequence[str]],
    *,
    rate: float,
    seed: int | str,
    unaccented: bool = False,
) -> str:
    return replace_phrases(text, rules, rate=rate, seed=seed, unaccented=unaccented)
