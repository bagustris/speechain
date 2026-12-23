"""
Author: Heli Qi
Affiliation: NAIST
Date: 2022.07
"""

from abc import ABC, abstractmethod
from contextlib import nullcontext
from typing import Any, Callable, Dict, List

import torch
from torch.amp import GradScaler

from speechain.model.abs import Model
from speechain.utilbox.import_util import import_class


class OptimScheduler(ABC):
    """OptimScheduler is the base class of all OptimScheduler objects that combine the
    roles of traditional optimizers and schedulers together. Its main job is optimizing
    the target model parameters and scheduling the learning rate during training.

    In this toolkit, we combine traditional optimizers and schedulers into a single class: OptimScheduler. Each
    OptimScheduler object has one built-in member optimizer (torch.optim.Optimizer) which is initialized automatically
    by `optim_type` and `optim_conf` given in your configuration.
    """

    def __init__(
        self,
        optim_type: str,
        optim_conf: Dict[str, Any],
        model: Model,
        distributed: bool = False,
        optim_loss: str = None,
        updated_modules: List[str] = None,
        step_per_update: int = 1,
        use_amp: bool = True,
        amp_dtype: str = "fp16",
        accum_grad: int = 1,
        ft_factor: float = 1.0,
        grad_clip: float = 1.0,
        grad_norm_type: float = 2.0,
        **sche_conf,
    ):
        """This initialization function initializes the general part shared by all
        OptimScheduler subclasses. At the end of this function, an interface function
        `sche_init()` is called to initialize the customized part of each OptimScheduler
        subclass.

        Args:
            # --- Arguments received from exp_cfg --- #
            model: speechain.model.abs.Model
                The pointer to the model whose parameters will be optimized by the built-in `torch.optim.Optimizer`.
            distributed: bool = False
                Whether the model to be optimized is distributed to multiple GPUs.
            use_amp: bool = True
                Whether the Automatic Mixed Precision (AMP) technique is used during back-propagation.
                If True, a built-in `torch.amp.GradScaler` will be initialized to calculate the gradients.
            amp_dtype: str = 'fp16'
                The precision of AMP. The gradients are only scaled for 'fp16' because 'bf16' has the same dynamic
                range as the full precision.
            accum_grad: int = 1
                The number of steps to accumulate gradients before optimization.
                The larger this argument is, the larger your virtual batches will be.
            ft_factor: float = 1.0
                The finetuning factor used to scale down the learning rates during training.
            # --- Arguments received from train_cfg --- #
            optim_type: str
                The optimizer query used to pick up the target Optimizer subclass from `torch.optim`
            optim_conf: Dict
                The optimizer configuration used to initialize the optimizer
            optim_loss: str = None
                The name of the target loss used in this _OptimScheduler_ object to calculate the gradients.
                If not given, the loss named `loss` will be used for optimization.
            updated_modules: str or List[str] = None
                This argument allows you to update only a part of parameters of the built-in model pointer.
                `updated_modules` indicate the names of your target modules in the built-in model pointer. The names of
                nested modules are given by dots, such as 'encoder.prenet'.
                Its value can be either a string (only one target module) or a list (multiple target modules).
                If not given, the entire model will be updated.
            step_per_update: int = 1
                The optimization interval for the built-in optimizer.
                It means that the parameter optimization will be done once every `step_per_update` steps.
            **sche_conf:
                The arguments used to initialize the customized part of this OptimScheduler.
                Mainly used to decide the learning rate scheduling strategy.
        """
        # initialize the general part of the scheduler
        assert (isinstance(accum_grad, int) and accum_grad >= 1) and (
            isinstance(step_per_update, int) and step_per_update >= 1
        ), (
            f"Both of accum_grad and step_per_update should be an integer equal to or larger than 1, "
            f"but got accum_grad={accum_grad} and step_per_update={step_per_update}."
        )
        self.model = model
        self.distributed = distributed

        # gradient-related arguments (loaded from exp_cfg)
        self.accum_grad = accum_grad
        self.grad_clip = grad_clip
        self.grad_norm_type = grad_norm_type
        self.ft_factor = ft_factor

        # optimization-related arguments (loaded from train_cfg)
        assert isinstance(optim_loss, str) or optim_loss is None, (
            "Your input optim_loss must be a single string or None! If it's not given, the loss named 'loss' will be "
            "used for optimization; If it's given as a string, the loss whose name matches your given string will be "
            "used for optimization."
        )
        self.optim_loss = optim_loss
        self.step_per_update = step_per_update

        # specific parameters are updated
        if updated_modules is not None:
            self.updated_modules = (
                updated_modules
                if isinstance(updated_modules, List)
                else [updated_modules]
            )
            # the modules are registered in the original model instead of its DDP wrapper
            _model = self.model.module if self.distributed else self.model
            # nested modules and tied parameters may be visited more than once
            self.params = list(
                dict.fromkeys(
                    param
                    for module in self.updated_modules
                    for param in _model.get_submodule(module).parameters()
                )
            )
        # all parameters of the model are returned
        else:
            self.updated_modules = None
            self.params = list(self.model.parameters())

        # initialize the optimizer part
        optim_class = import_class("torch.optim." + optim_type)
        self.optimizer = optim_class(params=self.params, **optim_conf)

        # Initialize the gradient scaler for AMP training
        self.scaler = GradScaler("cuda") if use_amp and amp_dtype == "fp16" else None

        # initialize the customized part of the scheduler
        self.sche_init(**sche_conf)

    @abstractmethod
    def sche_init(self, **sche_conf):
        """This abstract interface function is the customized initialization function
        which decides how the learning rate is scheduled as the training goes. This
        interface is mandatory to be overridden.

        Args:
            **sche_conf: Dict
                The arguments used to initialize the customized part of this OptimScheduler.
                For more details about the learning rate scheduling strategy, please refer to the docstring of
                `sche_init()` of your target OptimScheduler subclass.
        """
        raise NotImplementedError

    @property
    def loss_name(self) -> str:
        """The name of the loss used to calculate the gradients for this
        OptimScheduler."""
        return "loss" if self.optim_loss is None else self.optim_loss

    def get_real_step(self, step_num: int) -> int:
        """Get the number of the real step based on `accum_grad`."""
        return (step_num - 1) // self.accum_grad + 1

    def is_active(self, step_num: int) -> bool:
        """Whether the real step number of a training step meets the updating interval
        `step_per_update`."""
        return self.get_real_step(step_num) % self.step_per_update == 0

    def update(self, step_num: int, epoch_num: int, logger=None):
        """This function updates the learning rate and optimizes the target parameters
        by their gradients.

        Args:
            step_num: int
                The number of the current training step.
                This argument is used to update the learning rate for the current step by `self.update_lr()`.
            epoch_num: int
                The number of the current training epoch.
            logger:
                Lazily passed logger object. Used to record logging information during optimization.
        """
        # update the learning rate for the current step (scaled by the finetuning factor)
        real_step = self.get_real_step(step_num)
        curr_lr = self.update_lr(real_step=real_step, epoch_num=epoch_num)
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = self.ft_factor * curr_lr

        # update the model parameters only if the accumulation interval is met
        if step_num % self.accum_grad != 0:
            return

        # unscale the gradients in advance to enable gradient clipping in the amp setting
        # refer: https://pytorch.org/docs/1.10/notes/amp_examples.html#working-with-unscaled-gradients
        if self.scaler is not None:
            self.scaler.unscale_(self.optimizer)

        # apply the gradient clipping right before updating the target parameters
        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.params, max_norm=self.grad_clip, norm_type=self.grad_norm_type
        )

        # optimize the target parameters only when the values of gradients are finite
        if not torch.isfinite(grad_norm):
            if logger is not None:
                logger.info(
                    f"The grad_norm in the no.{real_step} real step is infinite! "
                    "So, the parameters are not updated in this step."
                )
        elif self.scaler is not None:
            self.scaler.step(self.optimizer)
        else:
            self.optimizer.step()

    @abstractmethod
    def update_lr(self, real_step: int, epoch_num: int) -> float:
        """This abstract interface function generates the learning rate by the input
        step number.

        Args:
            real_step: int
                The number of the real step for parameter optimization. Due to the existence of `self.accum_grad`,
                parameter optimization may not be done at each training step. The real step number here means the
                training steps where parameter optimization is done.

        Returns: float
            The learning rate used for parameter optimization in the current training step.
        """
        raise NotImplementedError

    def get_lr(self):
        """This function returns the current learning rate of the built-in
        `torch.optim.Optimizer` member.

        Returns: float
            The value of the learning rates obtained from `self.optimizer.param_groups`.
        """
        return self.optimizer.param_groups[0]["lr"]

    def state_dict(self) -> Dict:
        """This function returns the current status of the OptimScheduler object for
        checkpoint storage.

        Returns: Dict
            The status Dict containing the current status of the built-in `torch.optim.Optimizer` and the built-in
            `torch.amp.GradScaler` (if had).
        """
        return dict(
            optimizer=self.optimizer.state_dict(),
            scaler=self.scaler.state_dict() if self.scaler is not None else None,
        )

    def load_state_dict(self, state_dict: Dict[str, Any]):
        """This function loads the existing checkpoint information into the
        _OptimScheduler_ object as the starting status.

        Args:
            state_dict: Dict
                The status information loaded from the existing checkpoint.
        """
        # load the optimizer
        self.optimizer.load_state_dict(state_dict["optimizer"])
        # load the gradient scaler, the training may be resumed with another precision
        if self.scaler is not None and state_dict["scaler"] is not None:
            self.scaler.load_state_dict(state_dict["scaler"])

    def __repr__(self):
        """This function returns the description string of the _OptimScheduler_ object.
        There is a general description part shared by all the _OptimScheduler_
        subclasses.

        In this function, an interface hook function `extra_repr_fn()` will be called to generate the specific
        description part of each _OptimScheduler_ subclass.

        Returns: str
            The description string for the OptimScheduler object.
        """
        return (
            f"{self.__class__.__name__}("
            f"optimizer={self.optimizer.__class__.__name__}, "
            f"optim_loss={self.optim_loss}, "
            f"updated_modules={self.updated_modules}, " + self.extra_repr_fn() + ")"
        )

    def extra_repr_fn(self) -> str:
        """This interface hook function returns the specific part of the description
        string of the OptimScheduler object. The original implementation in the base
        class returns an empty string.

        In principle, this interface hook function must be overridden by each _OptimScheduler_ subclass.
        But there won't be any errors if you don't override it in your implementation.

        Returns: str
            The specific part of the description string of the OptimScheduler object.
        """
        return ""


def step_optim_sches(
    optim_sches: Dict[str, OptimScheduler],
    losses: Dict[str, torch.Tensor],
    time_func: Callable,
    step_num: int,
    epoch_num: int,
    logger=None,
) -> bool:
    """This function optimizes the model by all of its OptimSchedulers in a training
    step.

    The losses of all the OptimSchedulers are back-propagated before any parameter is updated, so they can share the
    same computational graph. If multiple losses are optimized, the parameters of each OptimScheduler only receive the
    gradients of its own loss.

    Args:
        optim_sches: Dict[str, OptimScheduler]
            All the OptimSchedulers of the model. They share the same model, scaler, and accum_grad.
        losses: Dict[str, torch.Tensor]
            The training loss Dict received from the `criterion_forward()` of the model.
        time_func: Callable
            The context function used to record the consumed time during gradient back-propagation and parameter
            optimization.
        step_num: int
            The number of the current training step.
        epoch_num: int
            The number of the current training epoch.
        logger:
            Lazily passed logger object. Used to record logging information during optimization.

    Returns: bool
        Whether the step is done. False means that the step is skipped because of non-finite losses.
    """
    main_sche = next(iter(optim_sches.values()))
    model, scaler = main_sche.model, main_sche.scaler
    is_accum_step = step_num % main_sche.accum_grad != 0

    # --- 0. Loss Preparation Part --- #
    # collect the parameters optimized by each loss in the current step
    loss2params = dict()
    for optim_sche in optim_sches.values():
        assert optim_sche.loss_name in losses.keys(), (
            f"The loss '{optim_sche.loss_name}' cannot be found in the losses {list(losses.keys())} returned by "
            "criterion_forward() of your model! Please specify 'optim_loss' of your OptimScheduler by one of them."
        )
        params = loss2params.setdefault(optim_sche.loss_name, [])
        if optim_sche.is_active(step_num):
            params.extend(p for p in optim_sche.params if p.requires_grad)

    # there is nothing to do if no OptimScheduler meets its updating interval
    remaining_losses = [name for name, params in loss2params.items() if len(params) > 0]
    if len(remaining_losses) == 0:
        # the consumed time of each step is still recorded for the training reports
        for name in optim_sches.keys():
            with time_func(["loss_backward_time", name]):
                pass
            with time_func(["optim_time", name]):
                pass
        return True

    # all the processes must make the same decision, otherwise DDP will wait for the skipped ones forever
    is_finite = torch.stack(
        [torch.isfinite(losses[name].detach()).all() for name in loss2params.keys()]
    ).all()
    if main_sche.distributed:
        is_finite = is_finite.int()
        torch.distributed.all_reduce(is_finite, op=torch.distributed.ReduceOp.MIN)
    if not is_finite:
        model.zero_grad()
        return False

    # DDP requires each parameter to receive its gradient exactly once in each step, so all the parameters that are not
    # optimized by the other losses are attached to the last one. The zero weights keep its gradients unchanged.
    if main_sche.distributed and len(loss2params) > 1:
        last_loss = remaining_losses[-1]
        other_params = {
            param for name in remaining_losses[:-1] for param in loss2params[name]
        }
        loss2params[last_loss] = [
            param
            for param in model.parameters()
            if param.requires_grad and param not in other_params
        ]
        other_losses = [losses[name] for name in loss2params if name != last_loss]
        losses = {**losses, last_loss: losses[last_loss] + 0 * sum(other_losses)}

    # --- 1. Loss Backward Part --- #
    for name, optim_sche in optim_sches.items():
        with time_func(["loss_backward_time", name]):
            # the loss shared by multiple OptimSchedulers is only back-propagated once
            if (
                optim_sche.is_active(step_num)
                and optim_sche.loss_name in remaining_losses
            ):
                remaining_losses.remove(optim_sche.loss_name)
                # average the loss for accumulation
                loss = losses[optim_sche.loss_name] / optim_sche.accum_grad
                # gradients are not synchronized among the processes until the accumulation is finished
                with (
                    model.no_sync()
                    if optim_sche.distributed and is_accum_step
                    else nullcontext()
                ):
                    (loss if scaler is None else scaler.scale(loss)).backward(
                        retain_graph=len(remaining_losses) > 0,
                        inputs=(
                            loss2params[optim_sche.loss_name]
                            if len(loss2params) > 1
                            else None
                        ),
                    )

    # --- 2. Model Optimization Part --- #
    for name, optim_sche in optim_sches.items():
        with time_func(["optim_time", name]):
            if optim_sche.is_active(step_num):
                optim_sche.update(step_num=step_num, epoch_num=epoch_num, logger=logger)

    if not is_accum_step:
        if scaler is not None:
            scaler.update()
        # the gradients of the parameters that are not optimized in the current step are also dropped
        model.zero_grad()
    return True
