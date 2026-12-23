"""The complete pipeline of training, resuming, and testing with a tiny speech chain model."""

import os
import subprocess
import sys

import pytest
import yaml

try:
    import torchvision  # noqa: F401
except Exception:
    pytest.skip("torchvision not available or incompatible", allow_module_level=True)

import torch

from speechain.optim_sche.abs import OptimScheduler
from speechain.runner import Runner
from speechain.utilbox.import_util import get_idle_port

TEXTS = ["Hello, the chain.", "It speaks while listening.", "A test in 1999."] * 4


class TestRunnerImport:
    def test_module_importable(self):
        import speechain.runner as runner

        assert runner is not None

    def test_runner_class_exists(self):
        assert Runner is not None


@pytest.mark.parametrize(
    "batch,is_empty",
    [
        (dict(text=["a"]), False),
        (dict(), True),
        # multiple dataloaders
        (dict(x=dict(text=["a"]), y=dict(text=["b"])), False),
        (dict(x=dict(), y=dict(text=["b"])), True),
        (dict(x=dict(text=["a"]), y=dict()), True),
        (dict(x=dict(text=["a"]), y=dict(text=[])), True),
    ],
)
def test_is_empty_batch(batch, is_empty):
    assert Runner.is_empty_batch(batch) == is_empty


class TestBuildOptimSches:
    class Args:
        distributed, use_amp, amp_dtype, resume = False, True, "fp16", False
        accum_grad, ft_factor, grad_clip, grad_norm_type = 1, 1.0, 1.0, 2.0

    @staticmethod
    def build(**updated_modules):
        model = torch.nn.ModuleDict(
            dict(encoder=torch.nn.Linear(2, 2), decoder=torch.nn.Linear(2, 2))
        )
        conf = dict(optim_type="AdamW", optim_conf=dict(lr=0.1), total_steps=10)
        cfg = {
            name: dict(
                type="cosine.CosineDecayLr", conf=dict(conf, updated_modules=modules)
            )
            for name, modules in updated_modules.items()
        }
        return Runner.build_optim_sches(model, cfg, TestBuildOptimSches.Args)

    def test_scaler_is_shared(self):
        optim_sches = self.build(a="encoder", b=["decoder"])
        assert all(isinstance(o, OptimScheduler) for o in optim_sches.values())
        assert optim_sches["a"].scaler is optim_sches["b"].scaler is not None

    @pytest.mark.parametrize(
        "modules",
        [
            dict(a="encoder", b=["decoder", "encoder"]),
            dict(a=None, b="decoder"),
            # a whole module and a part of it
            dict(a="encoder", b="encoder"),
        ],
    )
    def test_overlapping_parameters(self, modules):
        with pytest.raises(RuntimeError, match="multiple OptimSchedulers"):
            self.build(**modules)


@pytest.fixture(scope="module")
def config(tmp_path_factory, tiny_lm, tiny_unit_vocoder):
    """The experiment configuration of a tiny model."""
    path = tmp_path_factory.mktemp("runner")
    data = dict(
        unit=[" ".join(str((i + j) % 20) for j in range(9)) for i in range(12)],
        raw_text=TEXTS,
    )
    for name, content in data.items():
        lines = [f"utt{i:02d} {value}\n" for i, value in enumerate(content)]
        (path / f"idx2{name}").write_text("".join(lines))

    dataset = dict(
        dataset_type="unit_text.UnitTextDataset",
        dataset_conf=dict(
            main_data=dict(unit=str(path / "idx2unit"), text=str(path / "idx2raw_text"))
        ),
    )
    loader = dict(type="abs.Iterator", conf=dict(dataset, batch_size=4, shuffle=False))
    config = dict(
        data_cfg=dict(
            train=dict(
                type="block.BlockIterator",
                conf=dict(dataset, batch_len=100, shuffle=True),
            ),
            valid=loader,
            test=dict(test=loader),
        ),
        train_cfg=dict(
            model=dict(
                model_type="speech_chain_lm.SpeechChainLM",
                model_conf=dict(
                    pretrained_backbone=tiny_lm,
                    visual_infer_conf=dict(asr=dict(max_len=4), tts=dict(max_len=4)),
                    customize_conf=dict(
                        centroid_init=False,
                        tokenizer_conf=dict(unit_num=20),
                        vocoder_conf=dict(vocoder=tiny_unit_vocoder),
                    ),
                ),
                module_conf=dict(backbone=tiny_lm),
            ),
            optim_sches=dict(
                type="cosine.CosineDecayLr",
                conf=dict(
                    optim_type="AdamW",
                    optim_conf=dict(lr=1e-2),
                    warmup_steps=2,
                    total_steps=100,
                ),
            ),
        ),
        use_amp=True,
        amp_dtype="bf16",
        ngpu=1,
        train_num_workers=1,
        valid_num_workers=1,
        num_epochs=2,
        best_model_selection=[["valid", "accuracy", "max", 2]],
        last_model_number=2,
        visual_snapshot_number=1,
        visual_snapshot_interval=1,
        test_model="latest",
        infer_cfg=[
            dict(task="tts", tts=dict(max_len=6, cycle_weight=0.3, beam_size=2)),
            dict(task="asr", asr=dict(max_len=6, cycle_weight=0.3, beam_size=2)),
        ],
    )
    (path / "tiny.yaml").write_text(yaml.dump(config))
    return path / "tiny.yaml"


def start(config, *args):
    """Start a Runner process that saves its results next to the configuration file."""
    command = [sys.executable, "speechain/runner.py", "--config", str(config)]
    command += ["--train_result_path", str(config.parent / "exp"), *args]
    return subprocess.Popen(
        command,
        cwd=os.environ["SPEECHAIN_ROOT"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )


def finish(*processes):
    """Wait for the processes and make sure that all of them succeed."""
    try:
        errors = [process.communicate(timeout=300)[1] for process in processes]
    finally:
        for process in processes:
            process.kill()
    for process, error in zip(processes, errors):
        assert process.returncode == 0, error[-3000:]


def test_unknown_precision_in_the_configuration(tmp_path, monkeypatch):
    """The choices of argparse are only checked for the command line."""
    from speechain.runner import Runner

    (tmp_path / "cfg.yaml").write_text("amp_dtype: bfloat16")
    argv = ["runner.py", "--config", str(tmp_path / "cfg.yaml"), "--train", "True"]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(Runner, "main", lambda args: None)
    with pytest.raises(AssertionError, match="bfloat16"):
        Runner.run()


@pytest.mark.parametrize(
    "flag, trusted",
    [([], False), (["--trust_checkpoint", "True"], True)],
)
def test_configuration_cannot_enable_the_unsafe_mode(
    tmp_path, monkeypatch, flag, trusted
):
    """Only the user can do that in the command line."""
    from speechain.runner import Runner

    (tmp_path / "cfg.yaml").write_text(f"trust_checkpoint: {not trusted}\nseed: 7")
    argv = ["runner.py", "--config", str(tmp_path / "cfg.yaml"), "--train", "True"]
    monkeypatch.setattr(sys, "argv", argv + flag)
    given = []
    monkeypatch.setattr(Runner, "main", given.append)
    Runner.run()
    assert given[0].trust_checkpoint is trusted and given[0].seed == 7


@pytest.mark.parametrize(
    "test, resume, has_checkpoint, is_initialized",
    [
        (False, False, True, True),
        # the training starts from scratch if there is no checkpoint
        (False, True, False, True),
        (False, True, True, False),
        (True, False, False, False),
    ],
)
def test_initialization_is_skipped_if_the_model_is_restored(
    tmp_path, monkeypatch, test, resume, has_checkpoint, is_initialized
):
    from argparse import Namespace

    from speechain import runner

    class FakeModel:
        def __init__(self, model_conf, **kwargs):
            self.model_conf = model_conf

        def cuda(self, device):
            return self

    monkeypatch.setattr(runner, "import_class", lambda name: FakeModel)
    if has_checkpoint:
        (tmp_path / "checkpoint.pth").touch()
    args = Namespace(test=test, resume=resume, train_result_path=str(tmp_path))
    args.trust_checkpoint = args.non_blocking = args.distributed = False
    origin = dict(
        pretrained_backbone="lm", pretrained_model="model.pth", init="kaiming"
    )
    model_cfg = dict(model_type="any", module_conf=dict(), model_conf=dict(origin))
    model_conf = runner.Runner.build_model(model_cfg, args, None).model_conf
    assert model_conf["init"] == "kaiming"
    assert ("pretrained_backbone" in model_conf) == is_initialized
    assert ("pretrained_model" in model_conf) == is_initialized
    # the configuration saved to the experiment folder is not changed
    assert model_cfg["model_conf"] == origin


needs_gpu = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Runner needs a GPU"
)


@needs_gpu
def test_training_resuming_and_testing(config, tiny_lm, request):
    exp_path = config.parent / "exp" / "tiny"

    # --- 1. Training --- #
    finish(start(config, "--train", "True", "--test", "False"))
    models = {path.name for path in (exp_path / "models").iterdir()}
    assert {"latest.pth", "epoch_2.pth", "2_last_average.pth"} <= models
    checkpoint = torch.load(exp_path / "checkpoint.pth", weights_only=True)
    assert checkpoint["start_epoch"] == 3

    # the original backbone is no longer needed by the trained model
    os.rename(tiny_lm, f"{tiny_lm}_moved")
    request.addfinalizer(lambda: os.rename(f"{tiny_lm}_moved", tiny_lm))

    # --- 2. Resuming --- #
    args = ["--train", "True", "--test", "False", "--resume", "True"]
    finish(start(config, *args, "--num_epochs", "3"))
    assert "epoch_3.pth" in {path.name for path in (exp_path / "models").iterdir()}
    # the log of the resumed training is saved separately
    log = (exp_path / "train1.log").read_text()
    assert "epoch no.3" in log and "epoch no.1" not in log

    # --- 3. Testing --- #
    finish(start(config, "--train", "False", "--test", "True"))
    results = {
        "tts" if "tts" in path.name else "asr": path / "latest" / "test"
        for path in exp_path.iterdir()
        if "task=" in path.name
    }
    for task, names in dict(tts=["unit", "wav"], asr=["text", "wer", "cer"]).items():
        for name in names:
            lines = (results[task] / f"idx2{name}").read_text().splitlines()
            assert len(lines) == len(TEXTS)
        assert "Overall" in (results[task] / "overall_results.md").read_text()
    assert len(list((results["tts"] / "wav").iterdir())) == len(TEXTS)


@needs_gpu
def test_distributed_training(config):
    """Two processes share the same GPU to train the model by DDP with gradient
    accumulation."""
    ddp_config = config.parent / "tiny_ddp.yaml"
    ddp_config.write_text(config.read_text())
    args = ["--train", "True", "--test", "False", "--accum_grad", "2"]
    args += ["--world_size", "2", "--dist_backend", "gloo"]
    args += ["--dist_url", f"tcp://127.0.0.1:{get_idle_port()}"]
    finish(*[start(ddp_config, *args, "--rank", str(rank)) for rank in range(2)])

    exp_path = config.parent / "exp" / "tiny_ddp"
    state_dict = torch.load(exp_path / "models" / "latest.pth", weights_only=True)
    assert all(torch.isfinite(value).all() for value in state_dict.values())
    assert not any(key.startswith("module.") for key in state_dict)
    assert (
        "The training part of epoch no.2 is finished"
        in (exp_path / "train.log").read_text()
    )
