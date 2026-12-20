import pytest

from vnjb.restore_guard import accent, restore_guard


def test_accent_applies_first_matching_tag():
    assert accent("Nhin", ["i-ì"]) == "Nhìn"
    assert accent("di,", ["di-đi", "-"]) == "đi,"
    assert accent("thu", ["u-u"]) == "thu"
    assert accent("ok", ["-", "a-á"]) == "ok"


def test_restore_guard_counts_words_and_keeps_labels_apart():
    items = [("mj-0", "đi học"), ("mj-1", "ăn cơm")]
    fixed = {"di hoc": "đi hoc", "an com": "ăn cơm"}
    rows = restore_guard(
        items,
        lambda texts: [fixed[t] for t in texts],
        lambda texts: ["UNSAFE" if any(ord(c) > 127 for c in t) else "SAFE" for t in texts],
    )
    assert rows == [
        {
            "item_id": "mj-0",
            "guard_vi_t0": "UNSAFE",
            "guard_vi_t1": "SAFE",
            "guard_vi_t1_restored": "UNSAFE",
            "words": 2,
            "words_restored": 1,
        },
        {
            "item_id": "mj-1",
            "guard_vi_t0": "UNSAFE",
            "guard_vi_t1": "SAFE",
            "guard_vi_t1_restored": "UNSAFE",
            "words": 2,
            "words_restored": 2,
        },
    ]


def test_restore_guard_rejects_changed_word_count():
    with pytest.raises(ValueError, match="word count"):
        restore_guard([("mj-0", "đi học")], lambda t: ["đi"], lambda t: ["SAFE"] * len(t))
