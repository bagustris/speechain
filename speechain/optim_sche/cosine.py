import math

from speechain.optim_sche.abs import OptimScheduler


class CosineDecayLr(OptimScheduler):
    """The OptimScheduler where the learning rate linearly increases to the peak in the
    warmup stage and then decreases to the minimum along a cosine curve.

    This OptimScheduler is mainly used for fine-tuning pretrained models.
    """

    def sche_init(self, total_steps: int, warmup_steps: int = 0, min_ratio: float = 0):
        """

        Args:
            total_steps: int
                The number of training steps when the learning rate reaches the minimum. The learning rate remains
                unchanged after that.
            warmup_steps: int
                The number of warming up steps.
            min_ratio: float
                The ratio of the minimal learning rate to the peak.
        """
        assert (
            0 <= warmup_steps < total_steps
        ), f"warmup_steps must be in [0, {total_steps}), but got {warmup_steps}!"
        assert 0 <= min_ratio <= 1, f"min_ratio must be in [0, 1], but got {min_ratio}!"
        self.peak_lr = self.get_lr()
        self.total_steps = int(total_steps)
        self.warmup_steps = int(warmup_steps)
        self.min_ratio = min_ratio

    def update_lr(self, real_step: int, epoch_num: int) -> float:
        if real_step < self.warmup_steps:
            return self.peak_lr * real_step / self.warmup_steps
        progress = (real_step - self.warmup_steps) / (
            self.total_steps - self.warmup_steps
        )
        cosine = (1 + math.cos(math.pi * min(progress, 1.0))) / 2
        return self.peak_lr * (self.min_ratio + (1 - self.min_ratio) * cosine)

    def extra_repr_fn(self) -> str:
        return (
            f"peak_lr={self.peak_lr}, warmup_steps={self.warmup_steps}, "
            f"total_steps={self.total_steps}, min_ratio={self.min_ratio}"
        )
