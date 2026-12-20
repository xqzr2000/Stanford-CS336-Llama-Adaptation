"""The training loop: everything around one optimizer step that a long paid run needs.

Run it with torchrun, one process per GPU (on Modal, track3/modal_train.py does this):

    torchrun --standalone --nproc_per_node=8 -m track3.trainer --config run.json

or on one CPU or GPU with ``python -m track3.trainer --config run.json``.

What it does, step by step:

* **Build.** The model from the depth dial, nanochat's optimizer and schedules with
  the depth-scaled plan (track3/schedule.py), and the packed data loader.
* **Resume.** If ``out_dir/checkpoints`` holds a checkpoint, continue from it
  exactly: weights, optimizer, loader buffer, step, and the guards' counters.
* **Train.** Each step logs the loss, tokens per second, MFU (the share of the GPUs'
  peak bfloat16 FLOP/s the model's own arithmetic used) and an estimated cost, to
  ``metrics.jsonl`` and the console.
* **Evaluate.** Validation bits per byte every ``eval_every`` steps and at the end; CORE
  (track3/core_eval.py) at the end and, optionally, every ``core_every`` steps on a subset.
* **Checkpoint** every ``checkpoint_minutes``, at milestones, when stopping, and at the end.
* **Stop cleanly** at ``max_steps``, at ``time_limit_minutes`` (a cost cap, and room
  before Modal's 24-hour limit), or when a file named ``STOP`` appears in ``out_dir``:
  in every case after saving a checkpoint and measuring validation bits per byte.

And the guards, because on 8 H100s a stuck or broken run costs about USD 38 an hour:

* **Spike guard.** If the loss is NaN or infinite, or stays above ``spike_factor``
  times its running average for ``spike_patience`` steps, reload the last checkpoint
  and carry on with the next batches (the batches that caused it are skipped). After
  ``max_rollbacks`` it stops instead.
* **Stall guard.** A watchdog thread ends the process if no step completes for
  ``stall_seconds``, so a hung collective doesn't bill for hours; on Modal the
  function then exits and can be restarted from the last checkpoint.
* **Slow-step check.** A step much slower than the run's typical step is logged as
  a warning: ApexLM lost two-thirds of its throughput to a silent recompile
  (docs/Track3-Research.md), and the pilot gate compares steady throughput with
  the expected number.
* **FlashAttention-3 check.** With ``attention_backend="fa3"``, the trainer first
  compares it with PyTorch's attention and stops if they disagree.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import threading
import time
from dataclasses import asdict
from pathlib import Path

import torch

from track3 import checkpoint
from track3 import distributed as D
from track3.atomic import read_json, write_json_atomic
from track3.attention import check_backends
from track3.config import TrainConfig
from track3.core_eval import check_bundle, evaluate_core, load_tasks
from track3.data import PackedLoader, TokenFiles
from track3.evaluate import bits_per_byte
from track3.model import build_model, config_for_depth
from track3.optim import build_optimizer
from track3.schedule import training_plan
from track3.tokenizer import Track3Tokenizer
from track3.train import grad_accum_steps, train_step

class SpikeGuard:
    """Flags a step whose loss is NaN/infinite, or the ``patience``-th loss in a row above
    ``factor`` times the running average (an exponential average, from step ``warmup`` on)."""

    def __init__(self, factor: float, patience: int, warmup: int = 50):
        self.factor, self.patience, self.warmup = factor, patience, warmup
        self.reset()

    def reset(self) -> None:
        self.ema, self.high_run = None, 0

    def bad(self, step: int, loss: float) -> bool:
        if not math.isfinite(loss):
            return True
        if self.ema is not None and step >= self.warmup:
            self.high_run = self.high_run + 1 if loss > self.factor * self.ema else 0
            if self.high_run >= self.patience:
                return True
        if self.high_run == 0:  # spikes don't feed the average they are judged against
            self.ema = loss if self.ema is None else 0.9 * self.ema + 0.1 * loss
        return False


class Watchdog:
    """Calls ``on_stall`` if ``ping`` isn't called for ``seconds``."""

    def __init__(self, seconds: float, on_stall):
        self.seconds, self.on_stall = seconds, on_stall
        self.last = time.monotonic()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._watch, daemon=True)

    def start(self) -> "Watchdog":
        if self.seconds > 0:
            self._thread.start()
        return self

    def ping(self) -> None:
        self.last = time.monotonic()

    def stop(self) -> None:
        self._stop.set()

    def _watch(self) -> None:
        while not self._stop.wait(min(10.0, self.seconds / 4)):
            if time.monotonic() - self.last > self.seconds:
                self.on_stall()
                return


def _stall() -> None:
    print(f"[rank {D.rank()}] STALL: no step finished within the stall limit; exiting so the run can resume from its last checkpoint", flush=True)
    os._exit(3)


def _any(flag: bool, device) -> bool:
    """True on every process if it is true on any (so all processes take the same branch)."""
    if D.world_size() == 1:
        return flag
    t = torch.tensor([1.0 if flag else 0.0], device=device)
    torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MAX)
    return bool(t.item())


def _mean(x: float, device) -> float:
    if D.world_size() == 1:
        return x
    t = torch.tensor([x], device=device, dtype=torch.float64)
    torch.distributed.all_reduce(t)
    return t.item() / D.world_size()


def _truncate_metrics(path: Path, step: int) -> None:
    """After a resume or rollback, drop logged lines from steps the run will redo."""
    if not path.exists():
        return
    lines = [ln for ln in path.read_text().splitlines() if ln.strip() and json.loads(ln).get("step", -1) < step]
    path.write_text("".join(ln + "\n" for ln in lines))


def run(cfg: TrainConfig) -> dict:
    info = D.setup()
    device, world, main = info.device, info.world_size, info.is_main
    out = Path(cfg.out_dir)
    ckpt_root, metrics_path = out / "checkpoints", out / "metrics.jsonl"
    if main:
        out.mkdir(parents=True, exist_ok=True)
        write_json_atomic(out / "config.json", asdict(cfg))
    D.barrier()
    torch.manual_seed(cfg.seed)

    # --- build ---------------------------------------------------------------------------------
    tok_meta = read_json(Path(cfg.tokenizer_dir) / "tokenizer_meta.json")
    mcfg = config_for_depth(cfg.depth, aspect_ratio=cfg.aspect_ratio, head_dim=cfg.head_dim,
                            sequence_len=cfg.sequence_len, vocab_size=tok_meta["vocab_size"],
                            window_pattern=cfg.window_pattern, head_gate=cfg.head_gate,
                            compute_dtype=cfg.compute_dtype)
    if cfg.attention_backend == "fa3":
        diffs = check_backends(device=device.type)
        D.print0(f"FlashAttention-3 against PyTorch attention, largest difference by window: {diffs}")
        if max(diffs.values()) > 0.05:
            raise RuntimeError(f"fa3 and sdpa disagree: {diffs}")
    model = build_model(mcfg, device=device, seed=cfg.seed, attention_backend=cfg.attention_backend)
    plan = training_plan(cfg.depth, cfg.param_data_ratio, None if cfg.total_batch_size < 0 else cfg.total_batch_size,
                         aspect_ratio=cfg.aspect_ratio, head_dim=cfg.head_dim, sequence_len=cfg.sequence_len,
                         vocab_size=tok_meta["vocab_size"], window_pattern=cfg.window_pattern, head_gate=cfg.head_gate)
    num_iterations = cfg.num_iterations if cfg.num_iterations > 0 else plan.num_iterations
    s = plan.lr_scale if cfg.lr_scale < 0 else cfg.lr_scale
    weight_decay = plan.weight_decay if cfg.weight_decay < 0 else cfg.weight_decay
    optimizer = build_optimizer(model, compile=cfg.compile, embedding_lr=cfg.embedding_lr * s,
                                unembedding_lr=cfg.unembedding_lr * s, matrix_lr=cfg.matrix_lr * s,
                                scalar_lr=cfg.scalar_lr * s, weight_decay=weight_decay)
    accum = grad_accum_steps(plan.total_batch_size, cfg.device_batch_size, cfg.sequence_len, world)
    files = TokenFiles.from_manifest(cfg.data_dir, "train")
    tokenizer = Track3Tokenizer.load(cfg.tokenizer_dir)
    token_bytes = torch.tensor(tokenizer.token_byte_lengths(), device=device)
    core_tasks = None
    if cfg.core_bundle:  # check now, not hours from now at the end of the run
        problems = check_bundle(cfg.core_bundle)
        if problems:
            raise RuntimeError("eval bundle differs from the recorded one:\n" + "\n".join(problems))
        core_tasks = load_tasks(cfg.core_bundle)
    flops_per_step = model.flops_per_token() * plan.total_batch_size
    counts = model.param_counts()

    # --- resume ----------------------------------------------------------------------------------
    step, loop = 0, {"rollbacks": 0, "train_seconds": 0.0, "poisoned": False}
    loader_state = None
    latest = checkpoint.latest(ckpt_root)
    if latest is not None:
        meta, loader_state = checkpoint.load(latest, model, optimizer)
        step, loop = meta["step"], {**loop, **meta.get("loop", {})}
        D.print0(f"resumed from {latest.name}")
    loader = PackedLoader(files, cfg.device_batch_size, cfg.sequence_len, info.rank, world, device, state=loader_state)
    if main:
        _truncate_metrics(metrics_path, step)
        D.print0(f"depth {cfg.depth}: {counts['total']/1e6:.0f}M parameters ({counts['scaling']/1e6:.0f}M scaling), "
                 f"{num_iterations} steps of {plan.total_batch_size:,} tokens, {world} processes x {accum} passes x "
                 f"{cfg.device_batch_size} x {cfg.sequence_len}; starting at step {step}")
    train_model = torch.compile(model, dynamic=False) if cfg.compile else model

    def save(at: int, milestone: bool = False) -> None:
        checkpoint.save(ckpt_root, at, model, optimizer, loader.state_dict(),
                        meta={"loop": loop, "milestone": milestone, "run": cfg.run}, keep=cfg.keep_checkpoints)

    if latest is None:
        save(0)  # so the spike guard always has somewhere to roll back to

    def evaluate() -> float:
        val = PackedLoader(TokenFiles.from_manifest(cfg.data_dir, "val"), cfg.device_batch_size, cfg.sequence_len,
                           info.rank, world, device)
        steps = max(1, cfg.eval_tokens // (cfg.device_batch_size * cfg.sequence_len * world))
        # The uncompiled module, in training mode: the model has no dropout, and leaving the
        # mode alone means torch.compile's guards never see it change.
        return bits_per_byte(model, iter(val), steps, token_bytes)

    def core(at: int, max_per_task: int) -> dict:
        res = evaluate_core(model, tokenizer, core_tasks, device, max_per_task)
        log({"step": at, "core": res["core"], "core_max_per_task": max_per_task, "core_centered": res["centered"]})
        D.print0(f"step {at:6d} | CORE {res['core']:.4f} ({'all' if max_per_task < 0 else max_per_task} examples per task)")
        return res

    def log(record: dict) -> None:
        if main:
            with open(metrics_path, "a") as f:
                f.write(json.dumps(record) + "\n")

    # --- train -----------------------------------------------------------------------------------
    watchdog = Watchdog(cfg.stall_seconds, _stall).start()
    started, last_ckpt = time.time(), time.time()
    guard, step_times = SpikeGuard(cfg.spike_factor, cfg.spike_patience), []
    stop_reason = "done"
    while step < num_iterations:
        # Decide together whether to stop or evaluate before this step.
        stop = (cfg.max_steps > 0 and step >= cfg.max_steps) or (out / "STOP").exists() or (
            cfg.time_limit_minutes > 0 and time.time() - started > cfg.time_limit_minutes * 60)
        if _any(stop, device):
            stop_reason = "max_steps" if cfg.max_steps > 0 and step >= cfg.max_steps else "stop requested or time limit"
            break
        if cfg.eval_every > 0 and step % cfg.eval_every == 0 and step > 0:
            bpb = evaluate()
            log({"step": step, "val_bpb": bpb})
            D.print0(f"step {step:6d} | validation {bpb:.4f} bits per byte")
            watchdog.ping()
        if core_tasks is not None and cfg.core_every > 0 and step % cfg.core_every == 0 and step > 0:
            core(step, cfg.core_max_per_task)
            watchdog.ping()

        if step == cfg.debug_nan_step and not loop["poisoned"]:
            loop["poisoned"] = True
            with torch.no_grad():
                model.lm_head.weight.fill_(float("nan"))

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        res = train_step(train_model, optimizer, loader.next_batch, accum, step, num_iterations, weight_decay)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0
        loss = _mean(res["loss"], device)
        watchdog.ping()

        # Spike guard: roll back to the last checkpoint, keeping the loader where it is.
        if _any(guard.bad(step, loss), device):
            latest = checkpoint.latest(ckpt_root)
            loop["rollbacks"] += 1
            D.print0(f"step {step:6d} | SPIKE GUARD: loss {loss}; rollback {loop['rollbacks']} of {cfg.max_rollbacks}")
            if latest is None or loop["rollbacks"] > cfg.max_rollbacks:
                stop_reason = "spike guard: no checkpoint to roll back to" if latest is None else "spike guard: too many rollbacks"
                break
            kept = {"rollbacks": loop["rollbacks"], "train_seconds": loop["train_seconds"], "poisoned": True}
            meta, _ = checkpoint.load(latest, model, optimizer)
            step = meta["step"]
            loop = {**loop, **meta.get("loop", {}), **kept}  # time spent on the discarded steps still counts
            guard.reset()
            if main:
                _truncate_metrics(metrics_path, step)
            log({"step": step, "event": "rollback", "rollbacks": loop["rollbacks"]})
            continue

        loop["train_seconds"] += dt
        step_times.append(dt)
        typical = sorted(step_times[-50:])[len(step_times[-50:]) // 2]
        slow = len(step_times) > 10 and dt > cfg.slow_step_factor * typical
        tok_s = plan.total_batch_size / dt
        mfu = flops_per_step / dt / (cfg.peak_flops * world) if device.type == "cuda" else None
        record = {"step": step, "loss": loss, "dt": dt, "tok_per_s": tok_s, "mfu": mfu, "lrm": res["lr_multiplier"],
                  "epoch": loader.epoch, "discarded": loader.discarded_share,
                  "cost_usd": loop["train_seconds"] / 3600 * cfg.usd_per_hour}
        if device.type == "cuda":
            record["mem_gb"] = torch.cuda.max_memory_allocated() / 2**30
        if slow:
            record["slow_step"] = True
        log(record)
        if main and (step % cfg.log_every == 0 or slow):
            eta = (num_iterations - step - 1) * typical / 60
            D.print0(f"step {step:6d}/{num_iterations} | loss {loss:.4f} | lrm {res['lr_multiplier']:.3f} | "
                     f"{dt * 1000:.0f} ms | {tok_s:,.0f} tok/s | MFU {'-' if mfu is None else f'{mfu:.1%}'} | epoch {loader.epoch} | "
                     f"~USD {record['cost_usd']:.2f} | ETA {eta:.1f} min" + (" | SLOW STEP" if slow else ""))
        step += 1

        due = time.time() - last_ckpt > cfg.checkpoint_minutes * 60 or step in cfg.milestones
        if _any(due, device):
            save(step, milestone=step in cfg.milestones)
            last_ckpt = time.time()
            watchdog.ping()

    # --- finish ----------------------------------------------------------------------------------
    watchdog.stop()
    finished = step >= num_iterations
    if not stop_reason.startswith("spike guard"):
        save(step, milestone=finished)
    bpb = None if stop_reason.startswith("spike guard") else evaluate()
    if bpb is not None:
        log({"step": step, "val_bpb": bpb})
    core_res = None
    if core_tasks is not None and bpb is not None:
        core_res = core(step, cfg.core_final_max_per_task)
    summary = {"run": cfg.run, "step": step, "num_iterations": num_iterations, "finished": finished,
               "stop_reason": stop_reason, "val_bpb": bpb,
               "core": None if core_res is None else core_res["core"],
               "core_max_per_task": None if core_res is None else core_res["max_per_task"],
               "core_results": None if core_res is None else core_res["results"], "rollbacks": loop["rollbacks"],
               "train_seconds": loop["train_seconds"], "wall_seconds_this_call": time.time() - started,
               "cost_usd_estimate": loop["train_seconds"] / 3600 * cfg.usd_per_hour,  # training steps only
               "tokens": step * plan.total_batch_size, "plan": plan.to_dict(), "params": counts,
               "world_size": world, "epoch": loader.epoch, "discarded": loader.discarded_share,
               "peak_memory_gb": torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else None,
               "median_step_seconds": sorted(step_times)[len(step_times) // 2] if step_times else None}
    if main:
        write_json_atomic(out / "summary.json", summary)
        D.print0(f"finished: {summary['stop_reason']} at step {step}; validation {bpb}; rollbacks {loop['rollbacks']}")
    D.cleanup()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a Track 3 model (see track3/trainer.py)")
    parser.add_argument("--config", required=True, help="path to a JSON file of TrainConfig fields")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override fields (JSON values)")
    args = parser.parse_args()
    d = read_json(args.config)
    for kv in args.set:
        k, v = kv.split("=", 1)
        try:
            d[k] = json.loads(v)
        except json.JSONDecodeError:
            d[k] = v
    run(TrainConfig.from_dict(d))


if __name__ == "__main__":
    main()
