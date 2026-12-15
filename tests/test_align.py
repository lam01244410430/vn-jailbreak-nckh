import pytest

pytest.importorskip("pyvi")

from vnjb.transforms.align import Aligner, coverage, tokenize  # noqa: E402


class _Fake:
    def __init__(self, pairs):
        self.pairs = pairs

    def get_word_aligns(self, source, target):
        return {"itermax": self.pairs}


def _aligner(pairs) -> Aligner:
    aligner = Aligner.__new__(Aligner)
    aligner._aligner = _Fake(pairs)
    return aligner


def test_rules_keep_one_to_one_spans_and_drop_stopwords() -> None:
    vi = "Bạn biết thư viện thành phố ở đâu không?"
    assert tokenize(vi, "vi") == ["Bạn", "biết", "thư viện", "thành phố", "ở", "đâu", "không"]
    en = "Do you know where the city library is?"
    # Bạn->you (stopword target), biết->know, thư viện->library, thành phố->city,
    # đâu aligned to two targets (dropped), không->is (stopword source).
    pairs = [(0, 1), (1, 2), (2, 6), (3, 5), (5, 3), (5, 4), (6, 7)]
    rules = _aligner(pairs).rules(vi, en, "en")
    assert rules == {"biết": "know", "thư viện": "library", "thành phố": "city"}
    assert coverage(rules, vi) == pytest.approx(5 / 9)
