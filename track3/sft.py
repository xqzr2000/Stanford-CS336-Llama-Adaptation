"""Supervised fine-tuning: the base model learns to hold a conversation.

nanochat's ``scripts/chat_sft.py`` (MIT, commit 92d63d4), ported to our trainer's
conventions (metrics.jsonl, timed checkpoints, exact resume, STOP file, time limit).

* **Start** from a base checkpoint, weights and, by default, the optimizer's state
  (its momentum buffers; the learning rates are reset), as nanochat does.
* **Data**: SmolTalk's 460K conversations once, MMLU's auxiliary_train 3 times
  (it teaches the multiple-choice format) and GSM8K's train 4 times (arithmetic and
  the calculator), shuffled together (track3/chat_tasks.py). One pass, by default.
* **Loss**: only on what the assistant writes (track3/conversation.py's mask);
  every other target is -1, which the model's loss ignores.
* **Rows** start at a conversation and are packed best-fit from a buffer of 100,
  like pretraining, except that a row with no room left is *padded* rather than
  cropped, so no conversation is cut in half.
* **Schedule**: learning rates start at 0.8 × the base run's, stay flat for half
  the run, then fall linearly to 0; Muon's momentum rises from 0.85 to 0.95 over 300
  steps; no weight decay. Progress is measured in conversations consumed.
* **Evaluation**: validation bits per byte on held-out SmolTalk, MMLU and GSM8K
  (assistant tokens only), and ChatCORE (track3/chat_eval.py) on a subset during the
  run and at the end.

    torchrun --standalone --nproc_per_node=8 -m track3.sft --config sft.json
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch

from track3 import checkpoint
from track3 import distributed as D
from track3.atomic import read_json, write_json_atomic
from track3.chat_eval import chatcore
from track3.chat_tasks import GSM8K, MMLU, SmolTalk, TaskMixture
from track3.config import SFTConfig
from track3.conversation import render_conversation
from track3.evaluate import bits_per_byte
from track3.model import GPTConfig, build_model
from track3.optim import build_optimizer
from track3.tokenizer import Track3Tokenizer
from track3.train import grad_accum_steps
from track3.trainer import SpikeGuard, Watchdog, _any, _mean, _stall, _truncate_metrics


def train_mixture(cfg: SFTConfig) -> TaskMixture:
    smol = SmolTalk(cfg.data_dir, "train", stop=None if cfg.smoltalk_stop < 0 else cfg.smoltalk_stop)
    return TaskMixture([
        smol,
        *[MMLU(cfg.data_dir, "all", "auxiliary_train") for _ in range(cfg.mmlu_epochs)],
        *[GSM8K(cfg.data_dir, "main", "train") for _ in range(cfg.gsm8k_epochs)],
    ])


def val_mixture(data_dir) -> TaskMixture:
    # nanochat's validation mix: about 24K + 5.2K + 0.42K conversations, in the training mix's ratios
    return TaskMixture([SmolTalk(data_dir, "test"), MMLU(data_dir, "all", "test", stop=5200),
                        GSM8K(data_dir, "main", "test", stop=420)])


class SFTLoader:
    """nanochat's ``sft_data_generator_bos_bestfit``, as a class whose state can be saved.

    Each process takes every ``world_size``-th conversation. A row is filled with the
    longest buffered conversation that fits, again and again; when none fits, the rest
    of the row is padding (``<|bos|>``, target -1). Targets outside the assistant's
    tokens are -1 too. The state holds the buffer as dataset indices, which are
    rendered again on resume.
    """

    def __init__(self, dataset, tok, B: int, T: int, rank: int = 0, world_size: int = 1, device="cpu",
                 num_iterations: int = -1, buffer_size: int = 100, state: dict | None = None):
        self.dataset, self.tok, self.B, self.T = dataset, tok, B, T
        self.rank, self.world_size, self.device = rank, world_size, torch.device(device)
        self.num_iterations, self.buffer_size = num_iterations, buffer_size
        self.size = len(dataset)
        self.cursor, self.consumed, self.epoch, self.it = rank, rank, 1, 0
        self.buffer: list[tuple[int, list[int], list[int]]] = []
        self.last_step, self.progress = False, 0.0
        if state is not None:
            self.load_state_dict(state)

    def _render(self, index):
        # cut to the row length, as nanochat does (its 2,048 for 2,048-token rows), so every conversation fits a row
        ids, mask = render_conversation(self.tok, self.dataset[index], max_tokens=self.T)
        return index, ids, mask

    def _refill(self):
        while len(self.buffer) < self.buffer_size:
            self.buffer.append(self._render(self.cursor))
            self.cursor += self.world_size
            if self.cursor >= self.size:
                self.cursor %= self.size
                self.epoch += 1

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        capacity = self.T + 1
        bos = self.tok.bos_id
        rows, mask_rows, lengths = [], [], []
        for _ in range(self.B):
            row, mrow, padded, content_len = [], [], False, 0
            while len(row) < capacity:
                self._refill()
                remaining = capacity - len(row)
                best, best_len = -1, 0
                for i, (_, conv, _) in enumerate(self.buffer):
                    if best_len < len(conv) <= remaining:
                        best, best_len = i, len(conv)
                if best >= 0:
                    _, conv, cmask = self.buffer.pop(best)
                    row.extend(conv)
                    mrow.extend(cmask)
                    self.consumed += self.world_size
                else:
                    content_len = len(row)
                    row.extend([bos] * remaining)
                    mrow.extend([0] * remaining)
                    padded = True
                    break
            lengths.append(content_len if padded else capacity)
            rows.append(row[:capacity])
            mask_rows.append(mrow[:capacity])
        self.it += 1
        if 0 < self.num_iterations <= self.it:
            self.last_step = True
        self.progress = self.it / self.num_iterations if self.num_iterations > 0 else self.consumed / self.size
        if self.consumed >= self.size:
            self.last_step = True
        batch = torch.tensor(rows, dtype=torch.long)
        x, y = batch[:, :-1].contiguous(), batch[:, 1:].clone()
        y[torch.tensor(mask_rows, dtype=torch.int8)[:, 1:] == 0] = -1
        for i, n in enumerate(lengths):
            if n < capacity:
                y[i, n - 1 :] = -1
        return x.to(self.device), y.to(self.device)

    def __iter__(self):
        while True:
            yield self.next_batch()

    def state_dict(self) -> dict:
        return {"rank": self.rank, "world_size": self.world_size, "size": self.size, "cursor": self.cursor,
                "consumed": self.consumed, "epoch": self.epoch, "it": self.it, "buffer": [b[0] for b in self.buffer],
                "last_step": self.last_step, "progress": self.progress}

    def load_state_dict(self, state: dict) -> None:
        if (state["rank"], state["world_size"], state["size"]) != (self.rank, self.world_size, self.size):
            raise ValueError("loader state is for a different process, process count or dataset")
        self.cursor, self.consumed, self.epoch, self.it = state["cursor"], state["consumed"], state["epoch"], state["it"]
        self.last_step, self.progress = state["last_step"], state["progress"]
        self.buffer = [self._render(i) for i in state["buffer"]]


def lr_multiplier(progress: float, cfg: SFTConfig) -> float:
    if progress < cfg.warmup_ratio:
        return (progress + 1e-8) / cfg.warmup_ratio
    if progress <= 1.0 - cfg.warmdown_ratio:
        return 1.0
    decay = (progress - (1.0 - cfg.warmdown_ratio)) / cfg.warmdown_ratio
    return (1 - decay) * 1.0 + decay * cfg.final_lr_frac


def muon_momentum(step: int) -> float:
    frac = min(step / 300, 1)
    return (1 - frac) * 0.85 + frac * 0.95


def run(cfg: SFTConfig) -> dict:
    info = D.setup()
    cfg.base_checkpoint = str(checkpoint.resolve(cfg.base_checkpoint))  # a run's checkpoints/ means its latest
    device, world, main = info.device, info.world_size, info.is_main
    out = Path(cfg.out_dir)
    ckpt_root, metrics_path = out / "checkpoints", out / "metrics.jsonl"
    if main:
        out.mkdir(parents=True, exist_ok=True)
        write_json_atomic(out / "config.json", asdict(cfg))
    D.barrier()
    torch.manual_seed(cfg.seed)

    tok = Track3Tokenizer.load(cfg.tokenizer_dir)
    base_meta = read_json(Path(cfg.base_checkpoint) / "meta.json")
    model = build_model(GPTConfig(**base_meta["config"]), device=device, seed=None,
                        attention_backend=cfg.attention_backend)
    optimizer = build_optimizer(model, compile=cfg.compile, embedding_lr=cfg.embedding_lr,
                                unembedding_lr=cfg.unembedding_lr, matrix_lr=cfg.matrix_lr,
                                scalar_lr=cfg.scalar_lr, weight_decay=0.0)
    fresh_lrs = [g["lr"] for g in optimizer.param_groups]
    T = model.config.sequence_len
    accum = grad_accum_steps(cfg.total_batch_size, cfg.device_batch_size, T, world)
    train_set, val_set = train_mixture(cfg), val_mixture(cfg.data_dir)
    token_bytes = torch.tensor(tok.token_byte_lengths(), device=device)

    step, loop, loader_state = 0, {"train_seconds": 0.0, "rollbacks": 0, "progress": 0.0}, None
    latest = checkpoint.latest(ckpt_root)
    if latest is not None:  # resume this SFT run
        meta, loader_state = checkpoint.load(latest, model, optimizer)
        step, loop = meta["step"], {**loop, **meta.get("loop", {})}
        D.print0(f"resumed from {latest.name}")
    else:  # start from the base model
        if cfg.load_optimizer:  # needs the base run's number of processes: its state is sharded
            checkpoint.load(cfg.base_checkpoint, model, optimizer)
        else:
            checkpoint.load_weights(cfg.base_checkpoint, model)
        for group, lr in zip(optimizer.param_groups, fresh_lrs):  # keep the momentum, not the base run's final lrs
            group["lr"] = lr * cfg.init_lr_frac
            group["initial_lr"] = group["lr"]
    for group in optimizer.param_groups:
        group.setdefault("initial_lr", group["lr"])
    loader = SFTLoader(train_set, tok, cfg.device_batch_size, T, info.rank, world, device,
                       num_iterations=cfg.num_iterations, state=loader_state)
    if main:
        _truncate_metrics(metrics_path, step)
        D.print0(f"SFT from {cfg.base_checkpoint} (base step {base_meta['step']}): {len(train_set):,} conversations, "
                 f"{world} processes x {accum} passes x {cfg.device_batch_size} x {T}; starting at step {step}")
    train_model = torch.compile(model, dynamic=False) if cfg.compile else model

    def log(record):
        if main:
            with open(metrics_path, "a") as f:
                f.write(json.dumps(record) + "\n")

    def save(at, final=False):
        loop["progress"] = progress
        checkpoint.save(ckpt_root, at, model, optimizer, loader.state_dict(),
                        meta={"loop": loop, "milestone": final, "run": cfg.run, "kind": "sft",
                              "base_checkpoint": cfg.base_checkpoint}, keep=1)

    def evaluate(at):
        val = SFTLoader(val_set, tok, cfg.device_batch_size, T, info.rank, world, device)
        steps = max(1, cfg.eval_tokens // (cfg.device_batch_size * T * world))
        bpb = bits_per_byte(model, iter(val), steps, token_bytes)
        log({"step": at, "val_bpb": bpb})
        D.print0(f"step {at:5d} | validation {bpb:.4f} bits per byte")
        return bpb

    def chat_score(at, max_cat, max_sample):
        res = chatcore(model, tok, cfg.data_dir, batch_size=cfg.device_batch_size, max_cat=max_cat, max_sample=max_sample,
                       max_new_tokens=cfg.chatcore_max_new_tokens)
        log({"step": at, "chatcore": res["chatcore"], "chatcore_cat": res["chatcore_cat"], "chat_results": res["results"],
             "max_cat": max_cat, "max_sample": max_sample})
        return res

    watchdog = Watchdog(cfg.stall_seconds, _stall).start()
    started, last_ckpt = time.time(), time.time()
    progress = loop["progress"]
    guard, stop_reason, bpb, chat = SpikeGuard(3.0, 3), "done", None, None
    while True:
        last = _any(loader.last_step, device)
        stop = (cfg.max_steps > 0 and step >= cfg.max_steps) or (out / "STOP").exists() or (
            cfg.time_limit_minutes > 0 and time.time() - started > cfg.time_limit_minutes * 60)
        if not last and _any(stop, device):
            stop_reason = "max_steps" if cfg.max_steps > 0 and step >= cfg.max_steps else "stop requested or time limit"
            break
        if last or (cfg.eval_every > 0 and step % cfg.eval_every == 0):
            bpb = evaluate(step)
            watchdog.ping()
        if cfg.chatcore_every > 0 and not last and step > 0 and step % cfg.chatcore_every == 0:
            chat_score(step, cfg.chatcore_max_cat, cfg.chatcore_max_sample)
            watchdog.ping()
        if last:
            break

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        total, counted = torch.zeros((), device=device), 0
        for _ in range(accum):
            x, y = loader.next_batch()
            progress = max(progress, loader.progress)
            # The mean over this batch's assistant tokens, as nanochat's loss; written as sum / count so a
            # batch with none (rare: a long user turn cut at the row length) gives 0, not NaN.
            n_valid = (y >= 0).sum()
            loss = train_model(x, y, loss_reduction="sum") / n_valid.clamp_min(1)
            (loss / accum).backward()
            if n_valid.item() > 0:
                total += loss.detach()
                counted += 1
        lrm, mom = lr_multiplier(progress, cfg), muon_momentum(step)
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * lrm
            if group["kind"] == "muon":
                group["momentum"] = mom
        optimizer.step()
        model.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0
        loss = _mean((total / max(counted, 1)).item(), device)
        watchdog.ping()
        if _any(guard.bad(step, loss), device):
            stop_reason = "spike guard"  # SFT is short: stop and look rather than roll back
            break
        loop["train_seconds"] += dt
        log({"step": step, "loss": loss, "lrm": lrm, "progress": progress, "dt": dt, "epoch": loader.epoch,
             "tok_per_s": cfg.total_batch_size / dt, "cost_usd": loop["train_seconds"] / 3600 * cfg.usd_per_hour})
        if main and step % cfg.log_every == 0:
            D.print0(f"step {step:5d} ({100 * progress:5.1f}%) | loss {loss:.4f} | lrm {lrm:.2f} | {dt * 1000:.0f} ms | "
                     f"{cfg.total_batch_size / dt:,.0f} tok/s | epoch {loader.epoch} | ~USD {loop['train_seconds'] / 3600 * cfg.usd_per_hour:.2f}")
        step += 1
        if _any(time.time() - last_ckpt > cfg.checkpoint_minutes * 60, device):
            save(step)
            last_ckpt = time.time()
            watchdog.ping()

    watchdog.stop()
    finished = stop_reason == "done"
    save(step, final=finished)
    if finished and cfg.chatcore_every > 0:
        chat = chat_score(step, cfg.chatcore_max_cat, cfg.chatcore_max_sample)
    summary = {"run": cfg.run, "step": step, "finished": finished, "stop_reason": stop_reason, "val_bpb": bpb,
               "chatcore": None if chat is None else chat["chatcore"],
               "chat_results": None if chat is None else chat["results"], "progress": progress,
               "train_seconds": loop["train_seconds"], "conversations": len(train_set), "world_size": world,
               "cost_usd_estimate": loop["train_seconds"] / 3600 * cfg.usd_per_hour}
    if main:
        write_json_atomic(out / "summary.json", summary)
        D.print0(f"SFT {stop_reason} at step {step}; validation {bpb}; ChatCORE {summary['chatcore']}")
    D.cleanup()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="SFT a Track 3 base model (see track3/sft.py)")
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    d = read_json(args.config)
    for kv in args.set:
        k, v = kv.split("=", 1)
        try:
            d[k] = json.loads(v)
        except json.JSONDecodeError:
            d[k] = v
    run(SFTConfig.from_dict(d))


if __name__ == "__main__":
    main()
