"""The cooperation of multiple OptimSchedulers in a training step."""

import copy
import os
from contextlib import nullcontext

import pytest

torch = pytest.importorskip("torch")

from speechain.optim_sche.abs import step_optim_sches
from speechain.optim_sche.cosine import CosineDecayLr

LR = 0.1


class ToyModel(torch.nn.Module):
    """Two losses share the encoder. 'aux' is only used by the first one."""

    def __init__(self):
        super().__init__()
        self.enc = torch.nn.Linear(4, 4)
        self.dec = torch.nn.Linear(4, 1)
        self.aux = torch.nn.Linear(4, 1)

    def forward(self, x):
        hidden = self.enc(x).tanh()
        enc_loss = self.aux(hidden).pow(2).mean()
        dec_loss = (self.dec(hidden) - 1).pow(2).mean()
        return dict(loss=enc_loss + dec_loss, enc_loss=enc_loss, dec_loss=dec_loss)


# each value is made up of the updated modules, optimized loss, and updating interval
SHARED_LOSS = dict(a=("enc", "loss", 1), b=(["dec", "aux"], "loss", 1))
OWN_LOSSES = dict(a=("enc", "enc_loss", 1), b=("dec", "dec_loss", 1))
OWN_INTERVALS = dict(a=("enc", "enc_loss", 2), b=("dec", "dec_loss", 1))
ALL_CONFS = [SHARED_LOSS, OWN_LOSSES, OWN_INTERVALS]


def no_timer(names):
    return nullcontext()


def build_optim_sches(model, conf, accum_grad=1, distributed=False):
    return {
        name: CosineDecayLr(
            optim_type="SGD",
            optim_conf=dict(lr=LR),
            model=model,
            distributed=distributed,
            use_amp=False,
            accum_grad=accum_grad,
            grad_clip=1e9,
            updated_modules=modules,
            optim_loss=loss,
            step_per_update=interval,
            total_steps=10**9,
        )
        for name, (modules, loss, interval) in conf.items()
    }


def build_data(seed=0, batch_num=8):
    torch.manual_seed(seed)
    model = ToyModel().double()
    return model, [torch.randn(8, 4).double() for _ in range(batch_num)]


def get_reference(model, conf, batches, accum_grad):
    """Calculate the gradients of each loss independently by the large batches."""
    model = copy.deepcopy(model)
    for step in range(1, len(batches) // accum_grad + 1):
        batch = torch.cat(batches[(step - 1) * accum_grad : step * accum_grad])
        updates = []
        for modules, loss, interval in conf.values():
            if step % interval != 0:
                continue
            modules = [modules] if isinstance(modules, str) else modules
            params = [p for m in modules for p in model.get_submodule(m).parameters()]
            grads = torch.autograd.grad(model(batch)[loss], params)
            updates += list(zip(params, grads))
        with torch.no_grad():
            for param, grad in updates:
                param -= LR * grad
    return model


def assert_same(model, reference):
    for param, ref_param in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(param, ref_param)


@pytest.mark.parametrize("conf", ALL_CONFS)
@pytest.mark.parametrize("accum_grad", [1, 2])
def test_same_as_independent_gradients(conf, accum_grad):
    model, batches = build_data()
    reference = get_reference(model, conf, batches, accum_grad)
    optim_sches = build_optim_sches(model, conf, accum_grad)
    for step, batch in enumerate(batches, 1):
        assert step_optim_sches(optim_sches, model(batch), no_timer, step, 1)
    assert_same(model, reference)
    # no gradient is left for the next step
    assert all(param.grad is None for param in model.parameters())


def test_non_finite_loss_is_skipped():
    model, batches = build_data()
    origin = copy.deepcopy(model)
    optim_sches = build_optim_sches(model, dict(main=(["enc", "dec"], "loss", 1)))
    losses = model(batches[0] * float("nan"))
    assert not step_optim_sches(optim_sches, losses, no_timer, 1, 1)
    assert_same(model, origin)
    assert step_optim_sches(optim_sches, model(batches[0]), no_timer, 2, 1)
    assert all(param.isfinite().all() for param in model.parameters())


def test_unknown_loss_name():
    model, batches = build_data()
    optim_sches = build_optim_sches(model, dict(main=("enc", "unknown", 1)))
    with pytest.raises(AssertionError, match="unknown"):
        step_optim_sches(optim_sches, model(batches[0]), no_timer, 1, 1)


def test_nested_and_tied_modules():
    model = torch.nn.ModuleDict(
        dict(body=torch.nn.ModuleDict(dict(a=ToyModel(), b=ToyModel())))
    )
    model["body"]["b"].enc = model["body"]["a"].enc
    optim_sche = build_optim_sches(model, dict(main=("body", "loss", 1)))["main"]
    assert len(optim_sche.params) == len(set(optim_sche.params)) == 10
    optim_sche = build_optim_sches(model, dict(main=("body.a.enc", "loss", 1)))["main"]
    assert optim_sche.params == list(model["body"]["a"].enc.parameters())


def test_gradient_scaler_is_only_used_for_fp16():
    model = ToyModel()
    conf = dict(optim_type="SGD", optim_conf=dict(lr=LR), model=model, total_steps=10)
    assert CosineDecayLr(use_amp=True, amp_dtype="fp16", **conf).scaler is not None
    assert CosineDecayLr(use_amp=True, amp_dtype="bf16", **conf).scaler is None
    assert CosineDecayLr(use_amp=False, amp_dtype="fp16", **conf).scaler is None


def test_resume_with_another_precision():
    model = ToyModel()
    conf = dict(optim_type="SGD", optim_conf=dict(lr=LR), model=model, total_steps=10)
    fp16 = CosineDecayLr(use_amp=True, amp_dtype="fp16", **conf)
    bf16 = CosineDecayLr(use_amp=True, amp_dtype="bf16", **conf)
    bf16.load_state_dict(fp16.state_dict())
    fp16.load_state_dict(bf16.state_dict())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="fp16 training needs a GPU")
def test_shared_scaler_of_fp16():
    model = ToyModel().cuda()
    optim_sches = {
        name: CosineDecayLr(
            optim_type="SGD",
            optim_conf=dict(lr=LR),
            model=model,
            amp_dtype="fp16",
            updated_modules=modules,
            total_steps=10,
        )
        for name, modules in dict(a="enc", b=["dec", "aux"]).items()
    }
    optim_sches["b"].scaler = optim_sches["a"].scaler
    origin = copy.deepcopy(model)
    # the initial scale is so large that the first steps may overflow, which should be recovered automatically
    for step in range(1, 9):
        with torch.autocast("cuda", dtype=torch.float16):
            losses = model(torch.randn(8, 4).cuda())
        assert step_optim_sches(optim_sches, losses, no_timer, step, 1)
    for param, origin_param in zip(model.parameters(), origin.parameters()):
        assert param.isfinite().all() and not torch.equal(param, origin_param)


def run_ddp_process(rank, init_file, output_path):
    os.environ.update(MASTER_ADDR="127.0.0.1")
    torch.set_num_threads(1)
    torch.distributed.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=2
    )
    results = []
    for conf in ALL_CONFS:
        for accum_grad in [1, 2]:
            model, batches = build_data()
            reference = get_reference(model, conf, batches, accum_grad)
            ddp_model = torch.nn.parallel.DistributedDataParallel(model)
            optim_sches = build_optim_sches(ddp_model, conf, accum_grad, True)
            for step, batch in enumerate(batches, 1):
                # each process only has a half of the batch
                batch = batch[rank * 4 : (rank + 1) * 4]
                is_sync = step % accum_grad == 0
                with nullcontext() if is_sync else ddp_model.no_sync():
                    losses = ddp_model(batch)
                assert step_optim_sches(optim_sches, losses, no_timer, step, 1)
            results += zip(model.state_dict().values(), reference.state_dict().values())

    # both of the processes skip the step if one of them meets a non-finite loss
    model, batches = build_data()
    ddp_model = torch.nn.parallel.DistributedDataParallel(model)
    optim_sches = build_optim_sches(ddp_model, SHARED_LOSS, distributed=True)
    batch = batches[0] * float("nan") if rank == 1 else batches[0]
    assert not step_optim_sches(optim_sches, ddp_model(batch), no_timer, 1, 1)
    assert step_optim_sches(optim_sches, ddp_model(batches[1]), no_timer, 2, 1)
    if rank == 0:
        torch.save(results, output_path)
    torch.distributed.destroy_process_group()


def test_ddp_is_the_same_as_large_batches(tmp_path):
    output_path = str(tmp_path / "results.pt")
    torch.multiprocessing.spawn(
        run_ddp_process, args=(str(tmp_path / "init"), output_path), nprocs=2
    )
    for param, ref_param in torch.load(output_path, weights_only=True):
        torch.testing.assert_close(param, ref_param)


def test_frozen_parameters_in_the_updated_modules():
    model, batches = build_data()
    model.enc.bias.requires_grad_(False)
    frozen, trained = model.enc.bias.clone(), model.enc.weight.clone()
    losses = model(batches[0])
    assert step_optim_sches(
        build_optim_sches(model, OWN_LOSSES), losses, no_timer, 1, 1
    )
    assert torch.equal(model.enc.bias, frozen)
    assert not torch.equal(model.enc.weight, trained)


def test_time_is_recorded_without_active_optim_sche():
    model, batches = build_data()
    conf = dict(a=("enc", "enc_loss", 2))
    names = []

    def timer(name_list):
        names.append(tuple(name_list))
        return nullcontext()

    assert step_optim_sches(
        build_optim_sches(model, conf), model(batches[0]), timer, 1, 1
    )
    assert names == [("loss_backward_time", "a"), ("optim_time", "a")]
