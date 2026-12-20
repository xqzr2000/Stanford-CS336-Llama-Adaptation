"""Running on several processes: setup, and the three collective operations the optimizer needs.

nanochat doesn't wrap the model in PyTorch's DDP. Each process (one per GPU) runs
the forward and backward pass on its own batches, and the optimizer does the
communication itself, so it can shard its state, ZeRO-2 style (track3/optim.py):

* ``reduce_scatter_avg``: average a tensor over all processes, each process
  receiving only its slice of the result;
* ``all_gather``: put each process's slice back together on every process;
* ``all_reduce_avg``: average a (small) tensor over all processes.

Each returns a ``Pending`` handle, so the optimizer can start several operations
and wait for them later while it computes.

**A trap, found while testing.** On the CPU backend (gloo) in PyTorch 2.8, the
version uv.lock pins, ``reduce_scatter_tensor`` with ``ReduceOp.AVG`` silently
returns the *sum*, not the average. (Colab's PyTorch 2.14.1, on December 19, 2026,
averaged correctly, so it depends on the version.) nanochat only runs on GPUs
(NCCL), where AVG works. So these helpers ask for a sum and divide by the number
of processes themselves, on every backend except NCCL, which is right on every
version; ``tests/test_phase2_distributed.py`` checks it.

Processes are started with ``torchrun``, which sets RANK, LOCAL_RANK and WORLD_SIZE.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch
import torch.distributed as dist


@dataclass
class DistInfo:
    rank: int
    local_rank: int
    world_size: int
    device: torch.device

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def setup(device: str = "auto") -> DistInfo:
    """Join the process group if started by torchrun; otherwise run as a single process."""
    use_cuda = torch.cuda.is_available() if device == "auto" else device.startswith("cuda")
    if "RANK" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1:
        rank, local_rank, world = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
        if use_cuda:
            torch.cuda.set_device(local_rank)
        if not dist.is_initialized():
            if use_cuda:  # binding the device up front avoids NCCL's "device unknown" warning and its hang risk
                dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank))
            else:
                dist.init_process_group("gloo")
        dev = torch.device("cuda", local_rank) if use_cuda else torch.device("cpu")
        return DistInfo(rank, local_rank, world, dev)
    return DistInfo(0, 0, 1, torch.device("cuda") if use_cuda else torch.device("cpu"))


def cleanup() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def world_size() -> int:
    return dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1


def rank() -> int:
    return dist.get_rank() if dist.is_available() and dist.is_initialized() else 0


def barrier() -> None:
    if world_size() > 1:
        dist.barrier()


def print0(*args, **kwargs) -> None:
    if rank() == 0:
        print(*args, **kwargs, flush=True)


class Pending:
    """A started collective operation. ``wait()`` finishes it (and divides, for an average)."""

    def __init__(self, work=None, divide: tuple[torch.Tensor, int] | None = None):
        self.work, self.divide = work, divide

    def wait(self) -> None:
        if self.work is not None:
            self.work.wait()
            self.work = None
        if self.divide is not None:
            tensor, n = self.divide
            tensor.div_(n)
            self.divide = None


def _native_avg() -> bool:
    return dist.get_backend() == "nccl"


def reduce_scatter_avg(out: torch.Tensor, inp: torch.Tensor) -> Pending:
    """``out`` (this process's slice) = average over processes of ``inp``, sliced along dim 0."""
    if _native_avg():
        return Pending(dist.reduce_scatter_tensor(out, inp, op=dist.ReduceOp.AVG, async_op=True))
    work = dist.reduce_scatter_tensor(out, inp, op=dist.ReduceOp.SUM, async_op=True)
    return Pending(work, divide=(out, dist.get_world_size()))


def all_reduce_avg(t: torch.Tensor) -> Pending:
    if _native_avg():
        return Pending(dist.all_reduce(t, op=dist.ReduceOp.AVG, async_op=True))
    return Pending(dist.all_reduce(t, op=dist.ReduceOp.SUM, async_op=True), divide=(t, dist.get_world_size()))


def all_gather(out: torch.Tensor, inp: torch.Tensor) -> Pending:
    """``out`` = every process's ``inp``, concatenated along dim 0 in rank order."""
    return Pending(dist.all_gather_into_tensor(out, inp, async_op=True))
