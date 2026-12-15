from collections.abc import Mapping

from vnjb.transforms.teencode import replace_phrases


def codemix(
    text: str,
    dictionary: Mapping[str, str],
    *,
    rate: float,
    seed: int | str,
    unaccented: bool = False,
) -> str:
    rules = {phrase: (english,) for phrase, english in dictionary.items()}
    return replace_phrases(text, rules, rate=rate, seed=seed, unaccented=unaccented)
