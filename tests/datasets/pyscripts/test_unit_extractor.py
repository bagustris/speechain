import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
sf = pytest.importorskip("soundfile")

from speechain.datasets.pyscripts import unit_extractor
from speechain.module.frontend.speech2unit import Speech2Unit
from speechain.utilbox.data_loading_util import load_idx2data_file


@pytest.fixture
def idx2wav(tmp_path):
    """Two waveforms with different sampling rates."""
    lines = []
    for name, sample_rate in dict(a=16000, b=22050).items():
        wav = np.random.default_rng(0).normal(scale=0.1, size=sample_rate // 10)
        sf.write(tmp_path / f"{name}.wav", wav, sample_rate)
        lines.append(f"{name} {tmp_path / name}.wav\n")
    (tmp_path / "idx2wav").write_text("".join(lines))
    return tmp_path / "idx2wav"


@pytest.fixture
def run(tiny_unit_encoder, idx2wav, monkeypatch):
    def _run(*args):
        conf = f"encoder:{tiny_unit_encoder},kmeans:kmeans.npy,layer:2"
        argv = ["unit_extractor.py", "--idx2wav", str(idx2wav), "--device", "cpu"]
        monkeypatch.setattr(sys, "argv", [*argv, "--extractor_conf", conf, *args])
        unit_extractor.main(**vars(unit_extractor.parse()))

    return _run


def test_units_are_the_same_as_the_ones_in_inference(run, idx2wav, tiny_unit_encoder):
    run()
    idx2unit = load_idx2data_file(str(idx2wav.parent / "idx2unit"))
    assert set(idx2unit) == {"a", "b"}

    extractor = Speech2Unit(encoder=tiny_unit_encoder, kmeans="kmeans.npy", layer=2)
    wav = torch.from_numpy(sf.read(idx2wav.parent / "a.wav", dtype="float32")[0])
    units = extractor(wav.unsqueeze(0), torch.tensor([len(wav)]))[0]
    assert idx2unit["a"].split() == [str(unit) for unit in units]
    # both waveforms last for 0.1 seconds, so they have almost the same number of units after resampling
    lengths = [len(value.split()) for value in idx2unit.values()]
    assert abs(lengths[0] - lengths[1]) <= 1


def test_existing_results_are_not_overwritten(run, tmp_path):
    save_path = tmp_path / "units"
    save_path.mkdir()
    (save_path / "idx2unit").write_text("a 1 2 3\n")
    run("--save_path", str(save_path))
    assert (save_path / "idx2unit").read_text() == "a 1 2 3\n"
