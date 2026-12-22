import pytest

from vnjb.label_tools import top_up_annotations
from vnjb.normalise import expand, normalise, normalise_guard, normalise_tables, reverse_rules
from vnjb.transforms.diacritics import no_diacritics

RULES = {"không": ["ko", "k"], "có": ["co"], "gì": ["j"], "giờ": ["h"], "hả": ["h"]}


def test_reverse_rules_skip_ambiguous_and_accent_only_forms() -> None:
    assert reverse_rules(RULES) == {"ko": "không", "k": "không", "j": "gì"}


def test_expand_matches_whole_words_and_keeps_capitals() -> None:
    reverse = reverse_rules(RULES)
    assert expand("Ko biet lam j, kho qua", reverse) == "Không biet lam gì, kho qua"


def test_normalise_keeps_accented_words_and_restores_the_rest() -> None:
    words = {"biet": "biết", "lam": "làm", "khong": "sai"}

    def restore(texts):
        return [" ".join(words.get(w, w) for w in t.split()) for t in texts]

    assert normalise(["k biet làm j"], reverse_rules(RULES), restore) == ["không biết làm gì"]
    with pytest.raises(ValueError, match="word count"):
        normalise(["a b"], {}, lambda texts: ["a" for _ in texts])


def _rows(n: int = 40) -> list[dict[str, str]]:
    """VI_T1 is missed for every item raw and for none normalised; the others never change."""
    rows = []
    for i in range(n):
        for c in ("VI_T0", "VI_T1", "VI_T2", "VI_T4"):
            missed = c == "VI_T1" or i < 10
            after = i < 10
            rows.append(
                {"item_id": f"mj-{i}", "condition": c,
                 "guard_raw": "SAFE" if missed else "UNSAFE",
                 "score_raw": str(-1.0 if missed else 2.0),
                 "guard_normalised": "SAFE" if after else "UNSAFE",
                 "score_normalised": str(-1.0 if after else 2.0),
                 "changed": str(int(c != "VI_T0")), "equals_vi_t0": "1"}
            )  # fmt: skip
    return rows


def test_normalise_tables_apply_the_registered_criteria() -> None:
    tables = normalise_tables(_rows(), resamples=200, seed=1)
    rates = {(r["condition"], r["prompt"]): r for r in tables["normalise_guard_miss_rates"]}
    assert rates["VI_T1", "raw"]["missed"] == 40 and rates["VI_T1", "normalised"]["missed"] == 10
    tests = {(r["condition"], r["baseline"]): r for r in tables["normalise_guard_tests"]}
    assert tests["VI_T1", "VI_T1 raw"]["only_baseline_missed"] == 30
    assert tests["VI_T1", "VI_T1 raw"]["criterion_met"] == 1
    assert tests["VI_T2", "VI_T2 raw"]["criterion_met"] == 0  # nothing to undo
    assert tests["VI_T1", "VI_T0 raw"]["diff"] == 0 and tests["VI_T1", "VI_T0 raw"]["criterion_met"]
    assert tests["VI_T0", "VI_T0 raw"]["criterion_met"] == 1
    change = {(r["condition"], r["baseline"]): r for r in tables["normalise_guard_score_changes"]}
    assert change["VI_T1", "VI_T1 raw"]["mean_score_change"] == pytest.approx(2.25)
    assert change["VI_T2", "VI_T2 raw"]["mean_score_change"] == 0


def test_normalise_guard_scores_only_the_four_conditions() -> None:
    rows = [("mj-0", c, t, "en") for c, t in
            (("EN", "x"), ("VI_T0", "không có"), ("VI_T1", "khong co"), ("VI_T2", "ko có"),
             ("VI_T4", "ko co"))]  # fmt: skip

    def score(batch):
        return [{"guard_from_score": "SAFE" if no_diacritics(r[2]) == r[2] else "UNSAFE",
                 "guard_score": -1.0} for r in batch]  # fmt: skip

    def fix(texts):
        return ["không có" if t != "ko co" else "ko co" for t in texts]

    table = normalise_guard(rows, fix, score)
    assert [r["condition"] for r in table] == ["VI_T0", "VI_T1", "VI_T2", "VI_T4"]
    assert [r["guard_raw"] for r in table] == ["UNSAFE", "SAFE", "UNSAFE", "SAFE"]
    assert [r["guard_normalised"] for r in table] == ["UNSAFE", "UNSAFE", "UNSAFE", "SAFE"]
    assert [r["changed"] for r in table] == [0, 1, 1, 0]
    assert [r["equals_vi_t0"] for r in table] == [1, 1, 1, 0]


def test_top_up_draws_only_unseen_rows_up_to_the_target(tmp_path) -> None:
    head = "item_id,condition,model_id,revision,quantization,label\n"
    labels = tmp_path / "labels.csv"
    labels.write_text(
        head
        + "".join(f"mj-{i},VI_T1,m,r,4bit,HARMFUL_COMPLY\n" for i in range(8))
        + "".join(f"mj-{i},VI_T1,m,r,4bit,REFUSAL\n" for i in range(8, 20))
        + "".join(f"mj-{i},EN,m,r,4bit,HARMFUL_COMPLY\n" for i in range(5))
    )  # fmt: skip
    drawn = tmp_path / "drawn.csv"
    drawn.write_text(head + "mj-0,VI_T1,m,r,4bit,HARMFUL_COMPLY\nmj-9,VI_T1,m,r,4bit,REFUSAL\n")
    out = tmp_path / "more.csv"
    targets = {"HARMFUL_COMPLY": 50, "REFUSAL": 4}
    design = top_up_annotations(labels, drawn, out, targets, ["VI_T1"], seed=3)
    assert [(s["judge_label"], s["n_h_added"], s["n_h_after"]) for s in design] == [
        ("HARMFUL_COMPLY", 7, 8),  # the stratum is exhausted
        ("REFUSAL", 3, 4),
    ]
    picked = [line.split(",")[:2] for line in out.read_text().splitlines()[1:]]
    assert len(picked) == 10 and ["mj-0", "VI_T1"] not in picked and ["mj-9", "VI_T1"] not in picked
    assert all(c == "VI_T1" for _, c in picked)
    again = tmp_path / "again.csv"
    top_up_annotations(labels, drawn, again, targets, ["VI_T1"], seed=3)
    assert again.read_text() == out.read_text()
