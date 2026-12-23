import copy
import shutil

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from transformers import AutoModelForCausalLM

from speechain.infer_func.causal_lm_decoding import score_targets
from speechain.model.speech_chain_lm import SpeechChainLM
from speechain.utilbox.data_loading_util import load_model_state_dict

UNIT_NUM = 20


def build_model(tiny_lm, result_path, pretrained=True, criterion_conf=None, **conf):
    model_conf = dict(customize_conf=dict(tokenizer_conf=dict(unit_num=UNIT_NUM)))
    model_conf["customize_conf"]["centroid_init"] = False
    model_conf["customize_conf"].update(conf)
    if pretrained:
        model_conf["pretrained_backbone"] = tiny_lm
    return SpeechChainLM(
        device=torch.device("cpu"),
        result_path=str(result_path),
        model_conf=model_conf,
        module_conf=dict(backbone=tiny_lm),
        criterion_conf=criterion_conf,
    )


@pytest.fixture
def model(tiny_lm, tmp_path):
    torch.manual_seed(0)
    return build_model(tiny_lm, tmp_path)


@pytest.fixture
def batch():
    return dict(
        tasks=[["tts", "asr"], ["asr"], ["tts"]],
        text=["Hello, the chain.", "It speaks.", "A longer sentence in 1999."],
        phn=[["HH", "AH0", "L", "OW1"], ["IH1", "T"], ["AH0", "<space>", "L"]],
        unit=[[1, 2, 3, 4, 5], [6, 7], [8, 9, 10]],
    )


class FakeVocoder(torch.nn.Module):
    sample_rate = 16000

    def synthesize(self, units):
        return [torch.zeros(320 * len(unit)) for unit in units]


class FakeUnitExtractor(torch.nn.Module):
    def forward(self, wav, wav_len):
        return [[1, 1, 2, 3, 3] for _ in wav]


class TestEmbeddingInitialization:
    CONF = dict(unit_extractor_conf=dict(kmeans="kmeans.npy", layer=2))

    def build(self, tiny_lm, tmp_path, encoder, **conf):
        conf = {"centroid_init": True, **copy.deepcopy(self.CONF), **conf}
        conf["unit_extractor_conf"]["encoder"] = encoder
        return build_model(tiny_lm, tmp_path, **conf)

    def test_similar_units_have_similar_vectors(
        self, tiny_lm, tiny_unit_encoder, tmp_path
    ):
        model = self.build(tiny_lm, tmp_path, tiny_unit_encoder)
        start = model.tokenizer.unit_start
        embedding = model.decoder.lm.get_input_embeddings().weight.detach()
        centroids = torch.from_numpy(np.load(f"{tiny_unit_encoder}/kmeans.npy"))
        centroids = (centroids - centroids.mean(dim=0)) / centroids.std(dim=0)
        distances = torch.pdist(embedding[start : start + UNIT_NUM])
        ratio = distances / torch.pdist(centroids)
        torch.testing.assert_close(ratio, ratio.mean().expand_as(ratio))

    @pytest.mark.parametrize("centroid_init", [True, False])
    def test_original_tokens_are_retained_and_new_ones_are_distinct(
        self, tiny_lm, tiny_unit_encoder, tmp_path, centroid_init
    ):
        model = self.build(
            tiny_lm, tmp_path, tiny_unit_encoder, centroid_init=centroid_init
        )
        embedding = model.decoder.lm.get_input_embeddings().weight.detach()
        origin = AutoModelForCausalLM.from_pretrained(tiny_lm)  # nosec B615
        origin = origin.get_input_embeddings()
        text_num = model.tokenizer.eos_text
        torch.testing.assert_close(embedding[:text_num], origin.weight[:text_num])
        scale = (embedding[:text_num] - embedding[:text_num].mean(dim=0)).norm(dim=-1)
        assert torch.pdist(embedding[text_num:]).min() > 0.1 * scale.mean()

    def test_unit_number_mismatch(self, tiny_lm, tiny_unit_encoder, tmp_path):
        with pytest.raises(AssertionError, match="unit_num is 10"):
            self.build(
                tiny_lm,
                tmp_path,
                tiny_unit_encoder,
                tokenizer_conf=dict(unit_num=10),
            )


class TestTraining:
    def test_all_the_parameters_are_trained(self, model, batch):
        model.train()
        losses, metrics = model(batch)
        losses["loss"].backward()
        for name, param in model.named_parameters():
            assert param.grad is not None and param.grad.isfinite().all(), name
            assert param.grad.abs().sum() > 0, name
        assert set(metrics) == {
            "loss",
            "accuracy",
            *["tts_loss", "tts_accuracy"],
            *["asr_loss", "asr_accuracy"],
        }

    @pytest.mark.parametrize("task", ["tts", "asr"])
    def test_a_single_task_uses_all_the_layers(self, model, batch, task):
        """Otherwise DDP will complain about unused parameters when a batch only has the
        data of one task."""
        model.train()
        losses, metrics = model(dict(batch, tasks=[[task]] * 3))
        losses["loss"].backward()
        assert all(param.grad is not None for param in model.parameters())
        assert f"{task}_loss" in metrics and len(metrics) == 4

    def test_gradient_checkpointing(self, tiny_lm, tmp_path, batch):
        """It recomputes the layers in the backward stage without changing the gradients."""
        grads, call_nums = [], []
        for flag in [False, True]:
            torch.manual_seed(0)
            model = build_model(tiny_lm, tmp_path, gradient_checkpointing=flag).train()
            calls = []
            layer = model.decoder.lm.model.layers[0]
            layer.self_attn.register_forward_hook(lambda *args: calls.append(1))
            losses, _ = model(batch)
            losses["loss"].backward()
            grads.append(layer.mlp.up_proj.weight.grad)
            call_nums.append(len(calls))
        torch.testing.assert_close(grads[0], grads[1])
        assert call_nums == [2, 4]

    def test_loss_is_the_average_over_target_tokens(self, model, batch):
        """Compare with the sentence-by-sentence calculation of the decoding
        function."""
        model.eval()
        with torch.no_grad():
            metrics = model(batch)
        tokenizer = model.tokenizer
        # the first and third instances for TTS; the first and second instances for ASR
        inputs = dict(
            tts=[
                tokenizer.tts_input(batch["text"][i], batch["phn"][i]) for i in (0, 2)
            ],
            asr=[tokenizer.asr_input(batch["unit"][i]) for i in (0, 1)],
        )
        targets = dict(
            tts=[tokenizer.tts_target(batch["unit"][i]) for i in (0, 2)],
            asr=[tokenizer.asr_target(batch["text"][i]) for i in (0, 1)],
        )
        for task in ["tts", "asr"]:
            token_slice = getattr(tokenizer, f"{task}_slice")
            scores = score_targets(
                model.decoder, inputs[task], targets[task], token_slice
            )
            lens = [len(target) for target in targets[task]]
            loss = -sum(s * n for s, n in zip(scores, lens)) / sum(lens)
            assert metrics[f"{task}_loss"].item() == pytest.approx(loss, abs=1e-4)
        assert metrics["loss"].item() == pytest.approx(
            (metrics["tts_loss"] + metrics["asr_loss"]).item(), abs=1e-5
        )

    def test_targets_do_not_leak(self, model, batch):
        """The prediction of a token cannot depend on itself and the following ones."""
        model.eval()
        changed = copy.deepcopy(batch)
        changed["unit"][0][3] = 15
        with torch.no_grad():
            origin, new = model.module_forward(**batch), model.module_forward(**changed)
        # units 0-3 of the first instance are predicted by the tokens before the changed one
        torch.testing.assert_close(origin["tts_logits"][:4], new["tts_logits"][:4])
        assert not torch.allclose(origin["tts_logits"][4], new["tts_logits"][4])

    def test_task_weights(self, tiny_lm, tmp_path, batch):
        model = build_model(tiny_lm, tmp_path, task_weights=dict(tts=2.0))
        losses, metrics = model.train()(batch)
        assert "asr_loss" not in metrics
        torch.testing.assert_close(losses["loss"].detach(), 2 * metrics["tts_loss"])
        with pytest.raises(AssertionError, match="no data"):
            model(dict(batch, tasks=[["asr"]] * 3))

    def test_label_smoothing_of_each_task(self, tiny_lm, tmp_path):
        model = build_model(
            tiny_lm, tmp_path, criterion_conf=dict(label_smoothing=dict(tts=0.2))
        )
        assert model.ce_loss["tts"].label_smoothing == 0.2
        assert model.ce_loss["asr"].label_smoothing == 0.0

    def test_batches_of_multiple_dataloaders(self, model, batch):
        labeled = {key: value[:1] for key, value in batch.items()}
        pseudo = {key: value[1:] for key, value in batch.items()}
        # the phonemes of pseudo text are not dumped
        pseudo.pop("phn")
        merged = model.batch_preprocess_fn(dict(labeled=labeled, pseudo=pseudo))
        assert merged["tasks"] == batch["tasks"] and merged["text"] == batch["text"]
        assert merged["phn"][1] == model.tokenizer.text2phn("It speaks.")

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="AMP needs a GPU")
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
    def test_mixed_precision(self, model, batch, dtype):
        model.device = torch.device("cuda")
        model.cuda().train()
        with torch.autocast("cuda", dtype=dtype):
            losses, _ = model(batch)
        assert losses["loss"].dtype == torch.float32 and losses["loss"].isfinite()
        scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
        scaler.scale(losses["loss"]).backward()
        assert all(p.grad.dtype == torch.float32 for p in model.parameters())


class TestInitialization:
    def test_random_backbone(self, tiny_lm, tmp_path):
        model = build_model(tiny_lm, tmp_path, pretrained=False)
        embedding = model.decoder.lm.get_input_embeddings().weight
        std = model.decoder.lm.config.initializer_range
        assert embedding.std().item() == pytest.approx(std, rel=0.1)

    def test_backbone_conf(self, tiny_lm, tmp_path):
        model = SpeechChainLM(
            device=torch.device("cpu"),
            result_path=str(tmp_path),
            module_conf=dict(backbone=tiny_lm, backbone_conf=dict(num_hidden_layers=1)),
            model_conf=dict(
                pretrained_backbone=tiny_lm, customize_conf=dict(centroid_init=False)
            ),
        )
        assert len(model.decoder.lm.base_model.layers) == 1

    def test_checkpoint_round_trip(self, tiny_lm, tmp_path, model, batch):
        """The trained model can be recovered without the original backbone."""
        path = str(tmp_path / "model.pth")
        torch.save(model.state_dict(), path)
        new_model = build_model(tiny_lm, tmp_path, pretrained=False)
        new_model.load_state_dict(load_model_state_dict(path))
        embedding = new_model.decoder.lm.get_input_embeddings().weight
        assert new_model.decoder.lm.get_output_embeddings().weight is embedding
        with torch.no_grad():
            metrics, new_metrics = model.eval()(batch), new_model.eval()(batch)
        for name, value in metrics.items():
            torch.testing.assert_close(value, new_metrics[name])

    def test_original_backbone_is_not_needed_anymore(self, tiny_lm, tmp_path):
        backbone = str(tmp_path / "moved_backbone")
        shutil.copytree(tiny_lm, backbone)
        build_model(backbone, tmp_path / "exp")
        shutil.rmtree(backbone)
        build_model(backbone, tmp_path / "exp", pretrained=False)


class TestInference:
    def test_asr(self, model, batch):
        infer_conf = dict(asr=dict(beam_size=2, sample_num=2, cycle_weight=0.4))
        infer_conf["asr"]["max_len"] = 8
        with torch.inference_mode():
            outputs = model.eval().evaluate(dict(batch), dict(infer_conf, task="asr"))
        for name in ["text", "confid", "cer", "wer"]:
            assert len(outputs[name]["content"]) == 3
        assert "wav" not in outputs and "unit" not in outputs

    def test_tts(self, model, batch):
        model.speech_tools["vocoder"] = FakeVocoder()
        infer_conf = dict(tts=dict(sample_num=2, cycle_weight=0.4, max_len=8))
        with torch.inference_mode():
            outputs = model.eval().evaluate(
                dict(text=batch["text"]), dict(infer_conf, task="tts")
            )
        for i in range(3):
            unit = [int(u) for u in outputs["unit"]["content"][i].split()]
            assert 1 <= len(unit) == outputs["unit_len"]["content"][i] <= 8
            assert all(0 <= u < UNIT_NUM for u in unit)
            assert len(outputs["wav"]["content"][i]) == 320 * len(unit)
        assert outputs["wav"]["sample_rate"] == 16000

    def test_s2s_from_waveforms(self, model):
        model.speech_tools.update(
            vocoder=FakeVocoder(), unit_extractor=FakeUnitExtractor()
        )
        infer_conf = dict(task="s2s", asr=dict(max_len=8), tts=dict(max_len=8))
        with torch.inference_mode():
            outputs = model.eval().inference(
                infer_conf, feat=torch.randn(2, 800, 1), feat_len=torch.tensor([800, 9])
            )
        for name in ["text", "confid", "unit", "tts_confid", "wav"]:
            assert len(outputs[name]["content"]) == 2
        # both of the inputs have the same units
        assert outputs["text"]["content"][0] == outputs["text"]["content"][1]

    def test_cycle_weight_selects_the_candidate_that_recovers_the_input(
        self, model, monkeypatch
    ):
        """The reverse direction decides the result when cycle_weight is 1."""
        tokenizer = model.tokenizer
        candidates = [tokenizer.encode_unit([i, i + 1]) for i in range(6)]
        monkeypatch.setattr(
            "speechain.model.speech_chain_lm.generate_candidates",
            lambda **kwargs: [candidates],
        )
        source = dict(text="Hi.", phn=["HH", "AY1"])
        tts_scores = score_targets(
            model.decoder,
            [tokenizer.tts_input(**source)] * 6,
            [cand + [tokenizer.eos_unit] for cand in candidates],
            tokenizer.tts_slice,
        )
        asr_scores = score_targets(
            model.decoder,
            [tokenizer.asr_input([i, i + 1]) for i in range(6)],
            [tokenizer.asr_target("Hi.")] * 6,
            tokenizer.asr_slice,
        )
        for weight in [0.0, 0.3, 1.0]:
            scores = (1 - weight) * np.array(tts_scores) + weight * np.array(asr_scores)
            tokens, confid = model.decode("tts", [source], cycle_weight=weight)
            assert tokens == [candidates[scores.argmax()]]
            assert confid[0] == pytest.approx(scores.max(), abs=1e-4)

    @pytest.mark.parametrize("task", ["tts", "asr"])
    def test_cycle_scores_of_a_batch(self, model, batch, task):
        """Each candidate must recover the input of its own instance."""
        keys = ["text", "phn"] if task == "tts" else ["unit"]
        sources = [dict(zip(keys, v)) for v in zip(*[batch[key] for key in keys])]
        conf = dict(cycle_weight=0.5, beam_size=3, max_len=6)
        tokens, confid = model.decode(task, sources, **conf)
        for i, source in enumerate(sources):
            single_tokens, single_confid = model.decode(task, [source], **conf)
            assert tokens[i] == single_tokens[0]
            assert confid[i] == pytest.approx(single_confid[0], abs=1e-4)

    def test_maximum_length_grows_with_the_input(self, model, monkeypatch):
        max_lens = []

        def generate_candidates(max_len, inputs, **kwargs):
            max_lens.append(max_len)
            return [[[]] for _ in inputs]

        monkeypatch.setattr(
            "speechain.model.speech_chain_lm.generate_candidates", generate_candidates
        )
        for num in [10, 1000]:
            model.decode("tts", [dict(text="Hi.", phn=["AY1"] * num)])
            model.decode("asr", [dict(unit=[1, 2] * num)])
        model.decode("asr", [dict(unit=[1, 2] * 1000)], max_len=7)
        assert max_lens == [500, 100, 4000, 500, 7]

    def test_repeated_units(self, model, batch):
        """They are merged in the input of ASR and never generated by TTS."""
        conf = dict(asr=dict(max_len=5))
        repeated = [[u for u in unit for _ in range(3)] for unit in batch["unit"]]
        expected = model.inference(dict(conf), unit=batch["unit"])["confid"]
        assert model.inference(dict(conf), unit=repeated)["confid"] == expected
        # a repeated unit would be the best choice without the limitation
        with torch.no_grad():
            weight = model.decoder.lm.get_input_embeddings().weight
            weight[model.tokenizer.unit_start + 3] *= 100
        tokens, _ = model.decode(
            "tts",
            [dict(text=t, phn=p) for t, p in zip(batch["text"], batch["phn"])],
            max_len=8,
        )
        assert any(len(token) > 1 for token in tokens)
        for token in tokens:
            assert all(a != b for a, b in zip(token, token[1:]))

    @pytest.mark.parametrize(
        "infer_conf, inputs",
        [
            # the decoding arguments must be given for each direction
            (dict(beam_size=16), dict(text=["Hi."])),
            (dict(task="vc"), dict(text=["Hi."])),
            (dict(task="asr"), dict(text=["Hi."])),
            (dict(task="tts"), dict(unit=[[1, 2]])),
        ],
    )
    def test_invalid_inputs(self, model, infer_conf, inputs):
        with pytest.raises(AssertionError):
            model.inference(infer_conf, **inputs)

    def test_visualization(self, model, batch):
        sample = {key: value[:1] for key, value in batch.items()}
        model.visual_infer_conf = dict(
            asr=dict(max_len=5), tts=dict(max_len=5), return_wav=False
        )
        records = dict(utt1=dict())
        for epoch in [1, 2]:
            with torch.inference_mode():
                logs = model.eval().visualize(
                    epoch=epoch, sample_index="utt1", epoch_records=records, **sample
                )
        assert {log["plot_type"] for log in logs} == {"curve", "text"}
        assert len(records["utt1"]["wer"]) == 2


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Hello, World!", "hello world"),
        ("It's 'fine'.", "it's fine"),
        ("...", ""),
        ("In 42.", "in forty two"),
    ],
)
def test_normalize_text(text, expected):
    assert SpeechChainLM.normalize_text(text) == expected
