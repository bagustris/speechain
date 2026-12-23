"""Every configuration of the speech chain recipe is built and trained for a step with a tiny backbone and dataset."""

import argparse
import os
import re
import subprocess
from contextlib import nullcontext
from glob import glob

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from speechain.model.speech_chain_lm import SpeechChainLM
from speechain.module.frontend.speech2unit import Speech2Unit
from speechain.optim_sche.abs import step_optim_sches
from speechain.runner import Runner
from speechain.utilbox.yaml_util import load_yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RECIPE = f"{ROOT}/recipes/unified_speechain/ljspeech"
INFER_CFG = f"{ROOT}/config/infer/unified_speechain"
EXP_CFGS = sorted(os.path.basename(p) for p in glob(f"{RECIPE}/exp_cfg/*.yaml"))
DATA_CFGS = sorted(os.path.basename(p) for p in glob(f"{RECIPE}/data_cfg/*.yaml"))


@pytest.fixture(scope="module")
def data_root(tmp_path_factory):
    path = tmp_path_factory.mktemp("data")
    indices = [f"utt{i}" for i in range(8)]
    data = dict(
        unit=["1 2 2 3"] * 8,
        raw_text=["It is a test."] * 8,
        phn=["['T', 'EH1', 'S', 'T', '.']"] * 8,
        part=[f"part{i % 4 + 1}" for i in range(8)],
        # the pseudo labels given by the model
        text=["It was a test."] * 8,
    )
    for subset in ["train", "valid", "test", "libritts_text"]:
        (path / subset).mkdir()
        for name, values in data.items():
            lines = [f"{idx} {value}\n" for idx, value in zip(indices, values)]
            (path / subset / f"idx2{name}").write_text("".join(lines))
    return str(path)


def load_cfg(path, data_root, tmp_path, tiny_lm):
    with open(path) as f:
        lines = f.read().splitlines()
    replacements = {
        "data_root": data_root,
        "backbone": tiny_lm,
        "pseudo_text": f"{data_root}/train/idx2text",
        "pseudo_unit": f"{data_root}/train/idx2unit",
        "unlabeled_text": f"{data_root}/libritts_text/idx2raw_text",
        "batches_per_epoch": 2,
    }
    for i, line in enumerate(lines):
        key = line.split(":")[0]
        if key in replacements:
            lines[i] = f"{key}: {replacements[key]}"
    copy_path = tmp_path / "cfg.yaml"
    copy_path.write_text("\n".join(lines))
    return load_yaml(open(copy_path))


def build_iterators(data_cfg, train):
    args = argparse.Namespace(
        train=train, test=not train, seed=0, ngpu=1, distributed=False
    )
    args.train_num_workers = args.valid_num_workers = args.test_num_workers = 0
    args.pin_memory, args.same_proc_seed, args.report_per_steps = False, False, 1
    args.dataloader_num_workers = 0
    return Runner.build_iterators(data_cfg, args)


@pytest.mark.parametrize("name", EXP_CFGS)
def test_exp_cfg(name, data_root, tmp_path, tiny_lm, monkeypatch):
    # the K-means model is not downloaded in the unit test
    monkeypatch.setattr(Speech2Unit, "load_centroids", lambda: torch.randn(1000, 8))
    cfg = load_cfg(f"{RECIPE}/exp_cfg/{name}", data_root, tmp_path, tiny_lm)
    infer_cfgs = cfg["infer_cfg"]
    for path in [infer_cfgs] if isinstance(infer_cfgs, str) else infer_cfgs:
        assert os.path.exists(f"{ROOT}/{path}")

    model_cfg = dict(cfg["train_cfg"]["model"])
    assert model_cfg.pop("model_type") == "speech_chain_lm.SpeechChainLM"
    model = SpeechChainLM(
        device=torch.device("cpu"), result_path=str(tmp_path), **model_cfg
    ).train()
    optim_args = argparse.Namespace(
        distributed=False, use_amp=False, amp_dtype="bf16", resume=False
    )
    optim_args.accum_grad, optim_args.ft_factor = 1, 1.0
    optim_args.grad_clip, optim_args.grad_norm_type = 1.0, 2.0
    optim_sches = Runner.build_optim_sches(
        model, cfg["train_cfg"]["optim_sches"], optim_args
    )

    iterators = build_iterators(cfg["data_cfg"], train=True)
    train = iterators["train"]
    if isinstance(train, dict):
        assert len({len(iterator) for iterator in train.values()}) == 1
        batch = {key: next(iter(i.build_loader(1))) for key, i in train.items()}
    else:
        batch = next(iter(train.build_loader(1)))
    before = model.decoder.lm.get_input_embeddings().weight.detach().clone()
    losses, metrics = model(batch_data=batch, epoch=1)
    trained_tasks = {key[: -len("_loss")] for key in metrics if key.endswith("_loss")}
    assert trained_tasks == set(model.task_weights)
    assert step_optim_sches(optim_sches, losses, lambda *_: nullcontext(), 1, 1)
    after = model.decoder.lm.get_input_embeddings().weight
    assert torch.isfinite(after).all() and not torch.equal(before, after)


@pytest.mark.parametrize("name", DATA_CFGS)
def test_data_cfg(name, data_root, tmp_path, tiny_lm):
    cfg = load_cfg(f"{RECIPE}/data_cfg/{name}", data_root, tmp_path, tiny_lm)
    iterators = build_iterators(cfg, train=False)["test"]
    batch = next(iter(next(iter(iterators.values())).build_loader(1)))
    assert len(batch["text"]) == (4 if "part3" in name else 8)


@pytest.mark.parametrize("path", sorted(glob(f"{INFER_CFG}/*.yaml")))
def test_infer_cfg(path, data_root, tmp_path, tiny_lm):
    infer_cfg = load_yaml(open(path))
    model = SpeechChainLM(
        device=torch.device("cpu"),
        result_path=str(tmp_path),
        module_conf=dict(backbone=tiny_lm),
    ).eval()
    infer_cfg["return_wav"] = False
    infer_cfg[infer_cfg["task"]]["max_len"] = 5
    text = ["It is a test."]
    outputs = model.inference(
        infer_cfg, text=text, phn=[["T", "EH1"]], unit=[[1, 2, 3]]
    )
    assert "unit" in outputs if infer_cfg["task"] == "tts" else "wer" in outputs


@pytest.mark.parametrize("extra, is_valid", [("--resume", True), ("--unknown", False)])
def test_launcher_arguments(extra, is_valid):
    """An unknown argument must not hide the ones behind it."""
    root = os.environ["SPEECHAIN_ROOT"]
    command = ["bash", f"{root}/recipes/run.sh", "--task", "unified_speechain"]
    command += ["--dataset", "ljspeech", "--exp_cfg", "tiny", extra, "true"]
    command += ["--trust_checkpoint", "true", "--amp_dtype", "fp16"]
    command += ["--ft_factor", "0.1", "--test", "false"]
    result = subprocess.run(
        command,
        env={**os.environ, "SPEECHAIN_PYTHON": "echo"},
        capture_output=True,
        text=True,
    )
    assert (result.returncode == 0) == is_valid
    if is_valid:
        assert result.stdout.count("runner.py") == 1
        for argument in [
            "amp_dtype fp16",
            "ft_factor 0.1",
            "trust_checkpoint True",
            "resume True",
        ]:
            assert f"--{argument}" in result.stdout


def test_all_the_configurations_are_found():
    """The tests above would be skipped silently if the folders were moved."""
    assert len(EXP_CFGS) > 0 and len(DATA_CFGS) > 0
    assert len(glob(f"{INFER_CFG}/*.yaml")) > 0


@pytest.mark.parametrize(
    "launcher", sorted(glob(f"{ROOT}/recipes/*/**/run.sh", recursive=True))
)
def test_arguments_of_the_recipe_launchers(launcher):
    """recipes/run.sh exits if the launcher of a recipe forwards an unknown argument."""
    with open(launcher) as f:
        forwarded = set(re.findall(r'args="\$\{args\} --(\w+)', f.read()))
    with open(f"{ROOT}/recipes/run.sh") as f:
        available = set(re.findall(r"^        (\w+)\)$", f.read(), re.M))
    assert forwarded <= available
