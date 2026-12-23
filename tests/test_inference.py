"""Standalone inference with a tiny speech chain model saved in an experiment folder."""

import sys

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
sf = pytest.importorskip("soundfile")

from speechain import inference
from speechain.model.speech_chain_lm import SpeechChainLM


@pytest.fixture(scope="module")
def exp_path(tmp_path_factory, tiny_lm, tiny_unit_encoder, tiny_unit_vocoder):
    path = tmp_path_factory.mktemp("exp")
    model_cfg = dict(
        model_type="speech_chain_lm.SpeechChainLM",
        model_conf=dict(
            pretrained_backbone=tiny_lm,
            customize_conf=dict(
                tokenizer_conf=dict(unit_num=20),
                unit_extractor_conf=dict(
                    encoder=tiny_unit_encoder, kmeans="kmeans.npy", layer=2
                ),
                vocoder_conf=dict(vocoder=tiny_unit_vocoder),
            ),
        ),
        module_conf=dict(backbone=tiny_lm),
    )
    infer_cfg = [
        dict(task="tts", tts=dict(max_len=6, sample_num=2, cycle_weight=0.3)),
        dict(task="asr", asr=dict(max_len=5, beam_size=2)),
    ]
    exp_cfg = dict(train_cfg=dict(model=model_cfg), infer_cfg=infer_cfg)
    (path / "exp_cfg.yaml").write_text(yaml.dump(exp_cfg))

    model_cfg = {k: v for k, v in model_cfg.items() if k != "model_type"}
    model = SpeechChainLM(
        device=torch.device("cpu"), result_path=str(path), **model_cfg
    )
    (path / "models").mkdir()
    torch.save(model.state_dict(), path / "models" / "latest.pth")
    return path


@pytest.fixture
def run(exp_path, tmp_path, monkeypatch, capsys):
    def _run(*args):
        argv = ["inference.py", "--exp_path", str(exp_path), "--device", "cpu"]
        argv += ["--test_model", "latest", "--output_path", str(tmp_path / "out")]
        monkeypatch.setattr(sys, "argv", argv + list(args))
        inference.main()
        return tmp_path / "out", capsys.readouterr().out

    return _run


@pytest.fixture
def audio(tmp_path):
    paths = []
    for i, sample_rate in enumerate([16000, 22050]):
        wav = np.random.default_rng(i).normal(scale=0.1, size=sample_rate // 20)
        paths.append(str(tmp_path / f"utt{i}.wav"))
        sf.write(paths[-1], wav, sample_rate)
    return paths


class TestSpeechChainInference:
    def test_asr(self, run, audio):
        out, _ = run("--audio", *audio)
        lines = (out / "transcripts.txt").read_text(encoding="utf-8").splitlines()
        assert [line.split(" ")[0] for line in lines] == ["utt0", "utt1"]
        assert not list(out.glob("*.wav"))

    def test_tts(self, run):
        out, _ = run("--text", "Hello, world.", "It costs 3 dollars.")
        wavs = sorted(out.glob("*.wav"))
        assert len(wavs) == 2
        for path in wavs:
            wav, sample_rate = sf.read(path)
            assert sample_rate == 16000 and len(wav) >= 8 and np.isfinite(wav).all()

    def test_s2s(self, run, audio):
        out, _ = run("--task", "s2s", "--audio", audio[0])
        assert (out / "transcripts.txt").exists() and (out / "utt0.wav").exists()

    def test_task_is_decided_by_the_inputs(self, run, audio):
        with pytest.raises(AssertionError, match="--audio"):
            run("--task", "asr", "--text", "Hello.")
        with pytest.raises(AssertionError, match="--text"):
            run("--task", "tts", "--audio", audio[0])

    def test_infer_cfg_in_the_command_line(self, run, audio):
        out, _ = run("--audio", audio[0], "--infer_cfg", "asr:{max_len:1}")
        assert (out / "transcripts.txt").exists()


class TestResolveInferCfg:
    asr_cfg = dict(task="asr", asr=dict(beam_size=2))
    tts_cfg = dict(task="tts", tts=dict(beam_size=3))

    def resolve(self, task, *infer_cfg):
        return inference.resolve_infer_cfg(None, dict(infer_cfg=list(infer_cfg)), task)

    def test_first_suitable_one(self):
        assert self.resolve("asr", self.tts_cfg, self.asr_cfg) == self.asr_cfg
        assert self.resolve("tts", self.tts_cfg, self.asr_cfg) == self.tts_cfg
        # the configurations of the models with a single task don't have 'task'
        cfgs = [dict(beam_size=1), dict(beam_size=2)]
        assert self.resolve("asr", *cfgs) == cfgs[0]

    def test_exclusive_arguments(self):
        cfg = dict(
            shared_args=dict(use_amp=False), exclu_args=[self.tts_cfg, self.asr_cfg]
        )
        assert inference.resolve_infer_cfg(cfg, dict(), "asr") == dict(
            use_amp=False, **self.asr_cfg
        )

    def test_s2s_is_made_up_of_asr_and_tts(self):
        assert self.resolve("s2s", self.tts_cfg, self.asr_cfg) == dict(
            task="s2s", asr=dict(beam_size=2), tts=dict(beam_size=3)
        )


class TestResolveTask:
    class Args:
        def __init__(self, task=None, audio=None):
            self.task, self.audio = task, audio

    @pytest.mark.parametrize(
        "model_type, expected",
        [("ar_asr.ARASR", "asr"), ("nar_tts.FastSpeech2", "tts")],
    )
    def test_single_task_models(self, model_type, expected):
        model = torch.nn.Identity()
        assert inference.resolve_task(model, model_type, self.Args()) == expected
        with pytest.raises(AssertionError):
            inference.resolve_task(model, model_type, self.Args(task="s2s"))

    def test_unsupported_models(self):
        with pytest.raises(RuntimeError):
            inference.resolve_task(torch.nn.Identity(), "lm.LM", self.Args())
