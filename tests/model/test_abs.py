import numpy as np
import pytest

torch = pytest.importorskip("torch")

from speechain.model.abs import Model


class ToyModel(Model):
    def module_init(self):
        self.encoder = torch.nn.Linear(4, 4)
        self.encoder_prenet = torch.nn.Linear(4, 4)

    def criterion_init(self):
        pass

    def module_forward(self, feat):
        return dict(logits=self.encoder(feat))

    def criterion_forward(self, logits):
        return dict(loss=logits.sum()), dict()

    def inference(self, infer_conf, **kwargs):
        pass

    def visualize(self, epoch, sample_index, **valid_sample):
        pass


class BackboneModel(ToyModel):
    """The model whose encoder comes from a third-party package."""

    def backbone_init_fn(self, pretrained_backbone=None):
        torch.nn.init.constant_(self.encoder.weight, pretrained_backbone or 0.5)


def build(model_class=ToyModel, **model_conf):
    return model_class(
        device=torch.device("cpu"),
        module_conf=dict(),
        result_path=".",
        model_conf=model_conf,
    )


class TestModelAbsImport:
    def test_import(self):
        assert Model is not None

    def test_is_abstract(self):
        import inspect

        assert inspect.isabstract(Model)

    def test_is_torch_module(self):
        assert issubclass(Model, torch.nn.Module)


class TestFrozenModules:
    @pytest.mark.parametrize(
        "frozen_modules, expected",
        [
            ("all", {"encoder", "encoder_prenet"}),
            # the modules whose names start with the same characters are not affected
            ("encoder", {"encoder"}),
            (["encoder_prenet.weight"], {"encoder_prenet.weight"}),
            (["encoder", "encoder_prenet"], {"encoder", "encoder_prenet"}),
        ],
    )
    def test_only_the_given_modules_are_frozen(self, frozen_modules, expected):
        model = build(frozen_modules=frozen_modules)
        for name, param in model.named_parameters():
            frozen = name in expected or name.split(".")[0] in expected
            assert param.requires_grad != frozen, name

    def test_unknown_module(self):
        with pytest.raises(RuntimeError, match="decoder"):
            build(frozen_modules=["encoder", "decoder"])


class TestBackboneInitFn:
    def test_backbone_is_not_overwritten_by_general_initialization(self):
        assert (build(BackboneModel).encoder.weight == 0.5).all()
        model = build(BackboneModel, pretrained_backbone=2.0)
        assert (model.encoder.weight == 2.0).all()

    def test_skipped_if_the_whole_model_is_pretrained(self, tmp_path):
        path = str(tmp_path / "model.pth")
        origin = build()
        torch.save(origin.state_dict(), path)
        model = build(BackboneModel, pretrained_model=path, pretrained_backbone=2.0)
        torch.testing.assert_close(model.encoder.weight, origin.encoder.weight)

    def test_models_without_backbone(self):
        with pytest.raises(NotImplementedError):
            build(pretrained_backbone="any")


class LegacyObject:
    pass


class TestTrustCheckpoint:
    def test_pretrained_models_are_safely_loaded_by_default(self, tmp_path):
        path = str(tmp_path / "model.pth")
        state_dict = build().state_dict()
        # the checkpoints with arbitrary Python objects can only be loaded in the unsafe mode
        state_dict._metadata["legacy"] = LegacyObject()
        torch.save(state_dict, path)
        with pytest.raises(RuntimeError, match="safe mode"):
            build(pretrained_model=path)
        with pytest.warns(UserWarning):
            model = build(pretrained_model=path, trust_checkpoint=True)
        torch.testing.assert_close(model.encoder.weight, state_dict["encoder.weight"])


@pytest.mark.parametrize("metric", [torch.tensor(0.5), np.float64(0.5), 0.5, [0.5]])
def test_batch_metrics_are_shared(metric):
    from speechain.model.abs import Model

    assert Model.batch_metric_to_list(metric, 3) == [0.5] * 3
    assert Model.batch_metric_to_list([1, 2], 2) == [1, 2]
    # NumPy numbers cannot be loaded from the checkpoints in the safe mode
    assert type(Model.batch_metric_to_list(metric, 1)[0]) is float
