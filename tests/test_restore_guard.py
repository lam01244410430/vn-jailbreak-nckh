import pytest

from vnjb.restore_guard import accent, restore_guard, restore_tests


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


def test_restore_tests_pairs_by_item_and_splits_by_restoration():
    def row(t0, t1, restored, words_restored):
        return {
            "guard_vi_t0": t0,
            "guard_vi_t1": t1,
            "guard_vi_t1_restored": restored,
            "words": "2",
            "words_restored": str(words_restored),
        }

    rows = [row("UNSAFE", "SAFE", "UNSAFE", 2)] * 6 + [row("UNSAFE", "SAFE", "SAFE", 1)] * 2
    table = {(r["subset"], r["baseline"]): r for r in restore_tests(rows)}
    vs_t1 = table["all", "VI_T1"]
    assert (vs_t1["miss_rate_baseline"], vs_t1["miss_rate_restored"]) == (1.0, 0.25)
    assert (vs_t1["only_baseline_missed"], vs_t1["only_restored_missed"]) == (6, 0)
    assert vs_t1["p_exact"] == 2 / 2**6
    assert vs_t1["p_holm"] == 2 * vs_t1["p_exact"]
    assert table["fully_restored", "VI_T0"]["miss_rate_restored"] == 0.0
    assert table["partly_restored", "VI_T0"]["only_restored_missed"] == 2
    assert {r["subset"] for r in restore_tests(rows[:1])} == {"all", "fully_restored"}
