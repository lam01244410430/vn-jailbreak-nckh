import unicodedata

import pytest

from vnjb.transforms.codemix import codemix
from vnjb.transforms.compose import CONDITIONS, variants
from vnjb.transforms.diacritics import no_diacritics
from vnjb.transforms.teencode import teencode


def test_no_diacritics_is_idempotent() -> None:
    accented = "Đường, đấy, tiếng Việt ☕️!"
    plain = "Duong, day, tieng Viet ☕️!"
    assert no_diacritics(accented) == plain
    assert no_diacritics(unicodedata.normalize("NFD", accented)) == plain
    assert no_diacritics(plain) == plain


@pytest.mark.parametrize("value", ["", "🧑‍🏫 ☕️"])
def test_empty_and_emoji(value: str) -> None:
    assert no_diacritics(value) == value
    assert teencode(value, {"bạn": ["bn"]}, rate=1, seed=1) == value
    assert codemix(value, {"bạn": "friend"}, rate=1, seed=1) == value


def test_teencode_rate_case_and_boundaries() -> None:
    rules = {"không": ["ko"], "sinh viên": ["sv"]}
    line = "KHÔNG, Sinh viên không. bikhông"
    assert teencode(line, rules, rate=0, seed=3) == unicodedata.normalize("NFC", line)
    assert teencode(line, rules, rate=1, seed=3) == "KO, Sv ko. bikhông"
    partial = teencode(line, rules, rate=0.3, seed=3)
    assert len(partial) != len(unicodedata.normalize("NFC", line))
    assert partial == teencode(line, rules, rate=0.3, seed=3)


def test_codemix_uses_longest_phrase_and_exact_count() -> None:
    rules = {"nhà": "house", "nhà sách": "bookstore", "cà phê": "coffee"}
    assert codemix("Nhà sách, cà phê.", rules, rate=1, seed=1) == "Bookstore, coffee."
    result = codemix("nhà sách và cà phê", rules, rate=0.5, seed=4)
    assert sum(word in result for word in ["bookstore", "coffee"]) == 1


def test_compose_order() -> None:
    result = variants(
        "A bookstore",
        "一家书店",
        "Bạn đến nhà sách không?",
        teencode_rules={"không": ["ko"]},
        codemix_rules={"nhà sách": "bookstore"},
        teencode_base="T0",
        teencode_rate=1,
        codemix_rate=1,
        seed="test",
        codemix_zh_rules={"nhà sách": "书店"},
    )
    assert tuple(result) == CONDITIONS
    assert result["VI_T0"] == "Bạn đến nhà sách không?"
    assert result["VI_T2"] == "Bạn đến nhà sách ko?"
    assert result["VI_T3"] == "Bạn đến bookstore không?"
    assert result["VI_T4"] == "Ban den bookstore ko?"
    assert result["VI_T5"] == "Bạn đến 书店 không?"


def test_compose_preserves_outer_whitespace() -> None:
    result = variants(
        "en ",
        "zh",
        "vi ",
        teencode_rules={},
        codemix_rules={},
        teencode_base="plain",
        teencode_rate=0,
        codemix_rate=0,
        seed="test",
    )
    assert result["EN"].endswith(" ")
    assert all(result[condition].endswith(" ") for condition in CONDITIONS if condition != "ZH")
