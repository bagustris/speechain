import json
import os

import pytest

torch = pytest.importorskip("torch")

from speechain.module.vocoder.hifigan import HiFiGAN
from speechain.module.vocoder.unit_hifigan import UnitHiFiGAN


def load_conf(vocoder_path):
    with open(os.path.join(vocoder_path, "config.json")) as f:
        return json.load(f)


class TestUnitHiFiGAN:
    def test_waveform_lengths(self, tiny_unit_vocoder):
        vocoder = UnitHiFiGAN.from_pretrained(tiny_unit_vocoder)
        assert vocoder.sample_rate == 16000 and not vocoder.training
        wavs = vocoder.synthesize([[1, 2, 3], [4, 5]], predict_duration=False)
        # each unit is upsampled by 4 * 2
        assert [len(wav) for wav in wavs] == [24, 16]
        assert all(wav.abs().max() <= 1 for wav in wavs)

    def test_predicted_durations(self, tiny_unit_vocoder):
        vocoder = UnitHiFiGAN.from_pretrained(tiny_unit_vocoder)
        # the duration is exp(bias) - 1 if the projection has no weight
        vocoder.dur_predictor.proj.weight.zero_()
        vocoder.dur_predictor.proj.bias.fill_(torch.tensor(4.0).log())
        wav = vocoder.synthesize([[1, 2]])[0]
        repeated = vocoder.synthesize([[1, 1, 1, 2, 2, 2]], predict_duration=False)[0]
        torch.testing.assert_close(wav, repeated)
        # each unit has at least one frame
        vocoder.dur_predictor.proj.bias.fill_(-10.0)
        assert len(vocoder.synthesize([[1, 2]])[0]) == 16

    def test_vocoder_without_duration_predictor(self, tiny_unit_vocoder):
        conf = load_conf(tiny_unit_vocoder)
        conf.pop("dur_predictor_params")
        vocoder = UnitHiFiGAN(conf)
        with pytest.raises(AssertionError):
            vocoder.synthesize([[1, 2]])

    def test_unsupported_conditions(self, tiny_unit_vocoder):
        with pytest.raises(NotImplementedError, match="multispkr"):
            UnitHiFiGAN(dict(load_conf(tiny_unit_vocoder), multispkr=True))


class TestPaddingMode:
    @pytest.mark.parametrize("resblock_type", ["1", "2"])
    def test_same_parameters_and_lengths(self, resblock_type):
        dilations = [[1, 3, 5]] if resblock_type == "1" else [[1, 3]]
        conf = dict(
            in_channels=8,
            resblock_type=resblock_type,
            resblock_dilation_sizes=dilations,
            resblock_kernel_sizes=[3],
            upsample_kernel_sizes=[8],
            upsample_initial_channel=16,
            upsample_factors=[4],
        )
        reflect, zeros = HiFiGAN(**conf), HiFiGAN(**conf, padding_mode="zeros")
        zeros.load_state_dict(reflect.state_dict())
        x = torch.randn(1, 8, 20)
        assert reflect(x).shape == zeros(x).shape
        # only the outputs near the boundaries are different
        difference = (reflect(x) - zeros(x)).abs().flatten()
        assert difference.max() > 1e-6
        torch.testing.assert_close(reflect(x)[..., 36:44], zeros(x)[..., 36:44])
