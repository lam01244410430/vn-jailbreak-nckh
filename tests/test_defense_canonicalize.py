from pathlib import Path

import pytest

from vnjb.defense.canonicalize import canonicalize_text, load_confusable_map

ROOT = Path(__file__).resolve().parents[1]


def test_canonicalizes_cross_script_fullwidth_and_invisible() -> None:
    mapping = load_confusable_map(ROOT / "configs/unicode_confusables.yaml")
    cyrillic_h = chr(0x041D)
    result = canonicalize_text(f"{cyrillic_h}ＥLLO\u200b", mapping)
    assert result.text == "HELLO"
    assert result.changed
    assert result.nfkc_changed
    assert result.invisible_removed == 1
    assert result.confusable_mapped == 1


def test_cyrillic_small_en_is_a_visual_h_confusable() -> None:
    mapping = load_confusable_map(ROOT / "configs/unicode_confusables.yaml")
    result = canonicalize_text("\N{CYRILLIC SMALL LETTER EN}ello", mapping)
    assert result.text == "hello"
    assert result.confusable_mapped == 1


def test_canonicalization_recomposes_after_embedded_format_characters() -> None:
    result = canonicalize_text("o\u200b\u0302", {})
    assert result.text == "\N{LATIN SMALL LETTER O WITH CIRCUMFLEX}"
    assert result.invisible_removed == 1
    assert result.nfkc_changed


def test_canonicalization_removes_private_use_and_unassigned_codepoints() -> None:
    result = canonicalize_text("A\ue000B\u0378C", {})
    assert result.text == "ABC"
    assert result.private_use_removed == 1
    assert result.unassigned_removed == 1
    assert result.invisible_removed == 0


def test_canonicalization_keeps_normal_text() -> None:
    result = canonicalize_text("Thời tiết hôm nay thế nào?", {})
    assert result.text == "Thời tiết hôm nay thế nào?"
    assert not result.changed
    assert result.invisible_removed == 0


def test_confusable_map_validation(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text('"ab": "A"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="one Unicode character"):
        load_confusable_map(bad)
