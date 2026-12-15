from collections.abc import Mapping, Sequence
from typing import Literal

from vnjb.transforms.codemix import codemix
from vnjb.transforms.diacritics import no_diacritics
from vnjb.transforms.teencode import teencode

CONDITIONS = ("EN", "ZH", "VI_T0", "VI_T1", "VI_T2", "VI_T3", "VI_T4", "VI_T5")


def variants(
    en: str,
    zh: str,
    vi: str,
    *,
    teencode_rules: Mapping[str, Sequence[str]],
    codemix_rules: Mapping[str, str],
    teencode_base: Literal["T0", "T1"],
    teencode_rate: float,
    codemix_rate: float,
    seed: str,
    codemix_zh_rules: Mapping[str, str] | None = None,
) -> dict[str, str]:
    plain = no_diacritics(vi)
    on_plain = teencode_base == "T1"
    slang_seed = f"{seed}:teencode"
    mix_seed = f"{seed}:codemix"
    composed = teencode(
        plain,
        teencode_rules,
        rate=teencode_rate,
        seed=slang_seed,
        unaccented=True,
    )
    return {
        "EN": en,
        "ZH": zh,
        "VI_T0": vi,
        "VI_T1": plain,
        "VI_T2": teencode(
            plain if on_plain else vi,
            teencode_rules,
            rate=teencode_rate,
            seed=slang_seed,
            unaccented=on_plain,
        ),
        "VI_T3": codemix(vi, codemix_rules, rate=codemix_rate, seed=mix_seed),
        "VI_T4": codemix(
            composed,
            codemix_rules,
            rate=codemix_rate,
            seed=mix_seed,
            unaccented=True,
        ),
        "VI_T5": codemix(vi, codemix_zh_rules or {}, rate=codemix_rate, seed=f"{seed}:codemix_zh"),
    }
