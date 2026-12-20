"""Worker for tests/test_phase2_distributed.py, started with torchrun (CPU, gloo).

    python -m torch.distributed.run --standalone --nproc_per_node=2 tests/dist_worker.py MODE OUT_DIR [ARGS_JSON]

Modes:
    average      check that reduce_scatter_avg and all_reduce_avg really average
    steps        train a small model for a few steps on fixed micro-batches; save the weights
    resume       train with the data loader and checkpoints: either straight through, or
                 stopping after a checkpoint and resuming in a fresh process group
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from track3 import checkpoint, distributed as D  # noqa: E402
from track3.data import PackedLoader, TokenFiles  # noqa: E402
from track3.model import GPTConfig, build_model  # noqa: E402
from track3.optim import build_optimizer  # noqa: E402
from track3.train import train_step  # noqa: E402

V = 512


def small_model(seed=0):
    cfg = GPTConfig(sequence_len=32, vocab_size=V, n_layer=3, n_head=4, n_kv_head=2, n_embd=64,
                    window_pattern="SL", compute_dtype="float32")
    return build_model(cfg, seed=seed)


def micro_batches(n, seed=1, B=2, T=32):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        idx = torch.randint(0, V, (B, T + 1), generator=g)
        out.append((idx[:, :-1].contiguous(), idx[:, 1:].contiguous()))
    return out


def run_steps(world: int, rank: int, steps: int, per_step: int) -> torch.nn.Module:
    """Each step uses ``per_step`` micro-batches in total, split evenly over the processes."""
    model = small_model()
    opt = build_optimizer(model, compile=False, weight_decay=0.1)
    batches = micro_batches(steps * per_step)
    accum = per_step // world
    for step in range(steps):
        mine = batches[step * per_step + rank : (step + 1) * per_step : world]
        it = iter(mine)
        train_step(model, opt, lambda: next(it), accum, step, steps, 0.1)
    return model


def main():
    mode, out = sys.argv[1], Path(sys.argv[2])
    args = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
    info = D.setup("cpu")
    r, w = info.rank, info.world_size
    try:
        if mode == "average":
            x = torch.tensor([1.0, 2.0, 3.0, 4.0]) * (r + 1)
            part = torch.empty(4 // w)
            D.reduce_scatter_avg(part, x.clone()).wait()
            full = torch.empty(4)
            D.all_gather(full, part).wait()
            a = x.clone()
            D.all_reduce_avg(a).wait()
            if r == 0:
                (out / "average.json").write_text(json.dumps({"reduce_scatter_then_gather": full.tolist(), "all_reduce": a.tolist()}))
        elif mode == "steps":
            model = run_steps(w, r, args["steps"], args["per_step"])
            if r == 0:
                torch.save(model.state_dict(), out / "weights.pt")
        elif mode == "resume":
            total, stop = args["steps"], args.get("stop")
            files = TokenFiles(args["files"], bos_id=args["bos"])
            model = small_model()
            opt = build_optimizer(model, compile=False, weight_decay=0.1)
            ckpt_root = Path(args["ckpt"])
            start, state = 0, None
            if args.get("resume"):
                meta, state = checkpoint.load(checkpoint.latest(ckpt_root), model, opt)
                start = meta["step"]
            loader = PackedLoader(files, B=2, T=32, rank=r, world_size=w, state=state)
            for step in range(start, total):
                train_step(model, opt, loader.next_batch, 2, step, total, 0.1)
                if stop is not None and step + 1 == stop:
                    checkpoint.save(ckpt_root, step + 1, model, opt, loader.state_dict(), keep=1)
                    break
            if r == 0:
                torch.save(model.state_dict(), out / "weights.pt")
        else:
            raise SystemExit(f"unknown mode {mode}")
    finally:
        D.cleanup()


if __name__ == "__main__":
    main()
