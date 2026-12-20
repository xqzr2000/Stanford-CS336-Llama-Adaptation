"""Validation in bits per byte, nanochat's way (its ``nanochat/loss_eval.py``).

Mean cross-entropy per token depends on the tokenizer: a tokenizer that packs more
text into each token gets a higher loss per token for the same model quality.
Bits per byte divides it out: sum the loss (in nats) over the predicted tokens,
divide by the number of bytes of text those tokens stand for, and convert nats to
bits. Special tokens (like <|bos|>) and ignored targets (-1) are left out of both
sums. Because we use nanochat's validation shard, our numbers sit on the same
scale as nanochat's (0.718 for its depth-24 GPT-2 runs on ClimbMix), though not
the same text exactly, since the loaders pack it differently.

CORE, the other evaluation, arrives in part 5 of Phase 2.
"""

from __future__ import annotations

import math
from collections.abc import Iterator

import torch

from track3 import distributed as D


@torch.no_grad()
def bits_per_byte(model, batches: Iterator[tuple[torch.Tensor, torch.Tensor]], steps: int,
                  token_bytes: torch.Tensor) -> float:
    """Bits per byte over ``steps`` batches, summed across all processes."""
    device = token_bytes.device
    total_nats = torch.zeros((), dtype=torch.float32, device=device)
    total_bytes = torch.zeros((), dtype=torch.int64, device=device)
    for _ in range(steps):
        x, y = next(batches)
        nats = model(x, y, loss_reduction="none").view(-1)
        y = y.reshape(-1)
        nbytes = torch.where(y >= 0, token_bytes[y.clamp_min(0)], torch.zeros_like(y))
        total_nats += (nats * (nbytes > 0)).sum()
        total_bytes += nbytes.sum()
    if D.world_size() > 1:
        torch.distributed.all_reduce(total_nats)
        torch.distributed.all_reduce(total_bytes)
    n_bytes = total_bytes.item()
    return total_nats.item() / (math.log(2) * n_bytes) if n_bytes else float("inf")
