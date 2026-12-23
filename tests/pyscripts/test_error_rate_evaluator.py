from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
sf = pytest.importorskip("soundfile")

from speechain.pyscripts import error_rate_evaluator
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


@pytest.mark.parametrize(
    "seconds, covered, batch_sizes",
    [([1, 2], [30, 30], [2]), ([1, 40, 2], [30, 40, 30], [1, 1, 1])],
)
def test_long_waveforms_are_not_truncated(
    tmp_path, monkeypatch, seconds, covered, batch_sizes
):
    """Whisper is replaced by a model that outputs how many seconds it receives."""

    class FakeProcessor:
        feature_extractor = transformers.WhisperFeatureExtractor()

        def __call__(self, wavs, **kwargs):
            return self.feature_extractor(wavs, **kwargs)

        @staticmethod
        def batch_decode(tokens, **kwargs):
            return [str(round(t.item() / 100)) for t in tokens]

    received = []

    def generate(feat, attention_mask, **kwargs):
        received.append(feat.size(0))
        if attention_mask is None:
            return torch.full((feat.size(0),), feat.size(-1))
        return attention_mask.sum(dim=-1)

    model = SimpleNamespace(generate=generate, to=lambda device: None)
    model.eval = lambda: model
    monkeypatch.setattr(
        error_rate_evaluator,
        "WhisperForConditionalGeneration",
        SimpleNamespace(from_pretrained=lambda *args, **kwargs: model),
    )
    idx2wav = dict()
    for i, second in enumerate(seconds):
        idx2wav[f"utt{i}"] = str(tmp_path / f"utt{i}.wav")
        sf.write(idx2wav[f"utt{i}"], np.zeros(second * 16000), 16000)
    hypos = error_rate_evaluator.transcribe(
        idx2wav, FakeProcessor(), "openai/whisper", "en", batch_size=4
    )
    assert hypos == {f"utt{i}": str(second) for i, second in enumerate(covered)}
    # the shorter waveforms are not padded to the longest one
    assert received == batch_sizes
