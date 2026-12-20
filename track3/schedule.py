"""How long to train, how big each step is, and how the optimizer settings change during training.

All from nanochat's ``scripts/base_train.py`` (commit 92d63d4). nanochat tuned its
hyperparameters at depth 12 and carries them to other depths with three rules:

* **Tokens.** Train for ``ratio`` tokens per scaling parameter (9.5 on ClimbMix
  for the GPT-2 runs; see track3/model.py for "scaling parameters").
* **Batch size.** The best batch grows with the training horizon D as D^0.383
  (the "Power Lines" paper, arXiv 2505.13738), from 2^19 tokens at depth 12,
  rounded to a power of two.
* **Learning rates and weight decay.** Learning rates scale with the square root
  of the batch-size ratio; weight decay as sqrt(B/B_ref) * (D_ref/D), which keeps
  the "T_epoch" of arXiv 2405.13698 constant.

During training, the learning rate warms up for 40 steps, stays flat, then falls
linearly over the last 65% of steps to 5% of its peak. Muon's momentum rises from
0.85 to 0.97 over 400 steps and eases to 0.90 during the decay; Muon's weight decay
follows a cosine from its full value to zero.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from track3.model import config_for_depth, count_params
from track3.optim import WEIGHT_DECAY

B_REF = 2**19  # tokens per step that suit depth 12
REF_DEPTH = 12
WARMUP_STEPS = 40
WARMDOWN_RATIO = 0.65
FINAL_LR_FRAC = 0.05


@dataclass
class TrainingPlan:
    depth: int
    scaling_params: int
    param_data_ratio: float
    target_tokens: int
    total_batch_size: int  # tokens per optimizer step, across all GPUs
    num_iterations: int
    lr_scale: float  # multiply every base learning rate by this
    weight_decay: float  # Muon's weight decay at step 0

    @property
    def tokens(self) -> int:
        """Tokens actually trained on: a whole number of steps."""
        return self.num_iterations * self.total_batch_size

    def to_dict(self) -> dict:
        return {**asdict(self), "tokens": self.tokens}


def training_plan(depth: int, param_data_ratio: float = 9.5, total_batch_size: int | None = None, **config_kwargs) -> TrainingPlan:
    """The training horizon, batch size and scaled settings for a model of this depth."""
    scaling = count_params(config_for_depth(depth, **config_kwargs))["scaling"]
    target = int(param_data_ratio * scaling)
    d_ref = param_data_ratio * count_params(config_for_depth(REF_DEPTH, **config_kwargs))["scaling"]
    if total_batch_size is None:
        total_batch_size = 2 ** round(math.log2(B_REF * (target / d_ref) ** 0.383))
    return TrainingPlan(
        depth=depth,
        scaling_params=scaling,
        param_data_ratio=param_data_ratio,
        target_tokens=target,
        total_batch_size=total_batch_size,
        num_iterations=target // total_batch_size,
        lr_scale=(total_batch_size / B_REF) ** 0.5,
        weight_decay=WEIGHT_DECAY * math.sqrt(total_batch_size / B_REF) * (d_ref / target),
    )


def lr_multiplier(it: int, num_iterations: int, warmup: int = WARMUP_STEPS,
                  warmdown_ratio: float = WARMDOWN_RATIO, final_frac: float = FINAL_LR_FRAC) -> float:
    """Linear warmup, flat, then linear decay to ``final_frac`` over the last ``warmdown_ratio`` of steps."""
    warmdown = round(warmdown_ratio * num_iterations)
    if it < warmup:
        return (it + 1) / warmup
    if it <= num_iterations - warmdown:
        return 1.0
    progress = (num_iterations - it) / warmdown
    return progress + (1 - progress) * final_frac


def muon_momentum(it: int, num_iterations: int, warmdown_ratio: float = WARMDOWN_RATIO) -> float:
    warmdown = round(warmdown_ratio * num_iterations)
    start = num_iterations - warmdown
    if it < 400:
        frac = it / 400
        return (1 - frac) * 0.85 + frac * 0.97
    if it >= start:
        progress = (it - start) / warmdown
        return 0.97 * (1 - progress) + 0.90 * progress
    return 0.97


def muon_weight_decay(it: int, num_iterations: int, weight_decay: float) -> float:
    """Cosine from ``weight_decay`` to zero over the run."""
    return weight_decay * 0.5 * (1 + math.cos(math.pi * it / num_iterations))


def apply_schedule(optimizer, it: int, num_iterations: int, weight_decay: float) -> dict:
    """Set every group's learning rate, and Muon's momentum and weight decay, for step ``it``."""
    lrm = lr_multiplier(it, num_iterations)
    mom = muon_momentum(it, num_iterations)
    wd = muon_weight_decay(it, num_iterations, weight_decay)
    for group in optimizer.param_groups:
        group["lr"] = group["initial_lr"] * lrm
        if group["kind"] == "muon":
            group["momentum"] = mom
            group["weight_decay"] = wd
    return {"lr_multiplier": lrm, "muon_momentum": mom, "muon_weight_decay": wd}
