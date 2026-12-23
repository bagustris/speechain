import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from speechain.module.frontend.speech2unit import Speech2Unit


class TestSpeech2Unit:
    def test_same_as_the_nearest_centroids(self, tiny_unit_encoder):
        frontend = Speech2Unit(encoder=tiny_unit_encoder, kmeans="kmeans.npy", layer=2)
        wav = torch.randn(1, 400)
        units = frontend(wav, torch.tensor([400]))
        encoder = transformers.HubertModel.from_pretrained(tiny_unit_encoder).eval()
        with torch.no_grad():
            hidden = encoder(wav, output_hidden_states=True).hidden_states[2][0]
        distance = (hidden.unsqueeze(1) - frontend.centroids).norm(dim=-1)
        assert units == [distance.argmin(dim=-1).tolist()]
        assert frontend.output_size == 20
        # the centroids can be obtained without building the encoder
        centroids = Speech2Unit.load_centroids(tiny_unit_encoder, "kmeans.npy")
        torch.testing.assert_close(centroids, frontend.centroids)

    def test_encoder_with_pre_normalization(self, tiny_unit_encoder, tmp_path):
        torch.manual_seed(0)
        config = transformers.HubertConfig.from_pretrained(tiny_unit_encoder)
        config.update(dict(do_stable_layer_norm=True, feat_extract_norm="layer"))
        encoder = transformers.HubertModel(config).eval()
        encoder.save_pretrained(tmp_path)
        wav = torch.randn(1, 800)
        with torch.no_grad():
            hidden = encoder(wav, output_hidden_states=True).hidden_states[2][0]
        # each frame is a centroid, so it must be quantized into its own position
        np.save(tmp_path / "kmeans.npy", hidden.numpy())
        frontend = Speech2Unit(encoder=str(tmp_path), kmeans="kmeans.npy", layer=2)
        units = frontend(wav, torch.tensor([800]))
        assert units == [list(range(len(hidden)))]

    def test_padding_does_not_change_the_units(self, tiny_unit_encoder):
        frontend = Speech2Unit(encoder=tiny_unit_encoder, kmeans="kmeans.npy", layer=2)
        wavs = [torch.randn(500), torch.randn(320)]
        batch = torch.nn.utils.rnn.pad_sequence(wavs, batch_first=True).unsqueeze(-1)
        units = frontend(batch, torch.tensor([500, 320]))
        for wav, unit in zip(wavs, units):
            assert frontend(wav.unsqueeze(0), torch.tensor([len(wav)])) == [unit]

    def test_never_trained(self, tiny_unit_encoder):
        frontend = Speech2Unit(encoder=tiny_unit_encoder, kmeans="kmeans.npy", layer=2)
        frontend.train()
        assert not any(module.training for module in frontend.modules())
        assert not any(param.requires_grad for param in frontend.parameters())
