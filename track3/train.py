"""One optimizer step: gradient accumulation, the schedules, and the update.

The batch for one step is ``total_batch_size`` tokens across all processes. Each
process runs ``grad_accum`` forward-backward passes of B x T tokens, with the loss
divided by ``grad_accum`` so the summed gradients are the process's average; the
optimizer then averages across processes. So 8 processes x 4 passes and
1 process x 32 passes over the same 32 micro-batches compute the same update
(up to rounding), which ``tests/test_phase2_distributed.py`` checks with two
CPU processes against one.

The full training loop (logging, evaluation, checkpoints on a timer, the spike
and stall guards, and the Modal job) builds on this in part 4.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from track3.schedule import apply_schedule


def grad_accum_steps(total_batch_size: int, B: int, T: int, world_size: int) -> int:
    per_pass = B * T * world_size
    if total_batch_size % per_pass:
        raise ValueError(f"total batch {total_batch_size:,} tokens isn't a multiple of B*T*processes = {per_pass:,}")
    return total_batch_size // per_pass


def train_step(model, optimizer, next_batch: Callable[[], tuple[torch.Tensor, torch.Tensor]], grad_accum: int,
               step: int, num_iterations: int, weight_decay: float) -> dict:
    """Run one optimizer step. Returns this process's mean loss and the schedule values."""
    sched = apply_schedule(optimizer, step, num_iterations, weight_decay)
    total = torch.zeros((), device=next(model.parameters()).device)
    for _ in range(grad_accum):
        x, y = next_batch()
        loss = model(x, y)
        (loss / grad_accum).backward()
        total += loss.detach()
    optimizer.step()
    model.zero_grad(set_to_none=True)
    return {"loss": (total / grad_accum).item(), **sched}
