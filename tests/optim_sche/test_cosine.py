import pytest

torch = pytest.importorskip("torch")

from speechain.optim_sche.cosine import CosineDecayLr


def build(**kwargs):
    return CosineDecayLr(
        optim_type="AdamW",
        optim_conf={"lr": 1e-3},
        model=torch.nn.Linear(2, 2),
        use_amp=False,
        **kwargs,
    )


class TestCosineDecayLr:
    def test_warmup_reaches_the_peak(self):
        scheduler = build(total_steps=100, warmup_steps=10)
        lrs = [scheduler.update_lr(step, 1) for step in range(1, 11)]
        assert lrs == sorted(lrs)
        assert lrs[0] == pytest.approx(1e-4)
        assert lrs[-1] == pytest.approx(1e-3)

    def test_decays_to_the_minimum_and_stays(self):
        scheduler = build(total_steps=100, warmup_steps=10, min_ratio=0.1)
        lrs = [scheduler.update_lr(step, 1) for step in range(10, 101)]
        assert lrs == sorted(lrs, reverse=True)
        assert scheduler.update_lr(55, 1) == pytest.approx((1e-3 + 1e-4) / 2)
        assert lrs[-1] == pytest.approx(1e-4)
        assert scheduler.update_lr(1000, 1) == pytest.approx(1e-4)

    def test_no_warmup_starts_near_the_peak(self):
        assert build(total_steps=100).update_lr(1, 1) == pytest.approx(1e-3, rel=1e-3)

    @pytest.mark.parametrize(
        "conf",
        [
            dict(total_steps=10, warmup_steps=10),
            dict(total_steps=10, min_ratio=1.5),
        ],
    )
    def test_invalid_conf(self, conf):
        with pytest.raises(AssertionError):
            build(**conf)
