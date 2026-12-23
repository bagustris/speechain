import pytest

pytest.importorskip("transformers")

from speechain.pyscripts.error_rate_evaluator import get_error_rate


class TestGetErrorRate:
    def test_corpus_level_rate(self):
        refs = ["a b c d e f g h".split(), ["x", "y"]]
        hypos = ["a b c d e f g h".split(), ["x"]]
        rate = get_error_rate(refs, hypos)
        # 1 error in 10 words, while the average of sentence-level rates is 25%
        assert rate["value"] == pytest.approx(0.1)
        assert rate["low"] == 0 and rate["high"] == pytest.approx(0.5)

    def test_characters(self):
        rate = get_error_rate(["abcd", "ab"], ["abed", "ab"])
        assert rate["value"] == pytest.approx(1 / 6)

    def test_deterministic_confidence_interval(self):
        refs = [["a", "b"]] * 50
        hypos = [["a", "b"]] * 40 + [["a", "c"]] * 10
        rate = get_error_rate(refs, hypos)
        assert rate == get_error_rate(refs, hypos)
        assert rate["value"] == pytest.approx(0.1)
        assert rate["low"] < rate["value"] < rate["high"]
