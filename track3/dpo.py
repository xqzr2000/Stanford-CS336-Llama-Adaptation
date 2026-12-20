"""DPO: nudge the SFT model towards answers people preferred, without a reward model.

Direct Preference Optimisation (Rafailov et al., 2023, https://arxiv.org/abs/2305.18290).
For a prompt with a preferred answer *c* and a dispreferred one *r*, the policy π
(the model being trained) and a frozen reference π_ref (the SFT model it starts from)
each give the log-probability of each answer's tokens. The loss is

    −log σ( β · [ (log π(c) − log π_ref(c)) − (log π(r) − log π_ref(r)) ] )

It raises the chosen answer's probability relative to the reference, lowers the
rejected one's, and β (0.1) limits how far the policy moves from the reference.
``β · (log π − log π_ref)`` is the "implicit reward" of an answer; the logged
*accuracy* is how often the chosen answer's reward is the higher.

Only the answer's tokens count: the mask from track3/conversation.py (the user's
turn and the markers are excluded), so the prompt, shared by both answers,
cancels out. nanochat has no DPO; this is ours, with nanochat's optimizer.
Data: UltraFeedback binarized (track3/chat_tasks.py), ties dropped, conversations
longer than ``max_tokens`` skipped (not cut).

    torchrun --standalone --nproc_per_node=8 -m track3.dpo --config dpo.json
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

from track3 import checkpoint
from track3 import distributed as D
from track3.atomic import read_json, write_json_atomic
from track3.chat_tasks import UltraFeedback
from track3.config import DPOConfig
from track3.conversation import render_conversation
from track3.model import GPTConfig, build_model
from track3.optim import build_optimizer
from track3.tokenizer import Track3Tokenizer
from track3.trainer import Watchdog, _any, _mean, _stall, _truncate_metrics


def render_pairs(task: UltraFeedback, tok, max_pairs: int, max_tokens: int) -> list[tuple]:
    """(chosen ids, chosen mask, rejected ids, rejected mask) for up to ``max_pairs`` pairs, in order."""
    pairs = []
    for i in range(len(task)):
        ex = task[i]
        c_ids, c_mask = render_conversation(tok, ex["chosen"], max_tokens=10**9)
        r_ids, r_mask = render_conversation(tok, ex["rejected"], max_tokens=10**9)
        if max(len(c_ids), len(r_ids)) <= max_tokens and sum(c_mask) and sum(r_mask):
            pairs.append((c_ids, c_mask, r_ids, r_mask))
        if len(pairs) >= max_pairs:
            break
    return pairs


def collate(pairs, pad_id: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Rows chosen_0, rejected_0, chosen_1, ...: inputs and targets, targets -1 outside the answers."""
    seqs = [(ids, mask) for c_ids, c_mask, r_ids, r_mask in pairs for ids, mask in ((c_ids, c_mask), (r_ids, r_mask))]
    T = max(len(ids) for ids, _ in seqs) - 1
    x = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    y = torch.full((len(seqs), T), -1, dtype=torch.long)
    for i, (ids, mask) in enumerate(seqs):
        n = len(ids) - 1
        x[i, :n] = torch.tensor(ids[:-1])
        tgt = torch.tensor(ids[1:])
        tgt[torch.tensor(mask[1:]) == 0] = -1
        y[i, :n] = tgt
    return x.to(device), y.to(device)


def sequence_logp(model, x, y) -> torch.Tensor:
    """Sum of log-probabilities of each row's targets (ignoring -1)."""
    nll = model(x, y, loss_reduction="none").view(y.shape)  # 0 where the target is -1
    return -nll.sum(dim=1)


def dpo_loss(policy_logp, ref_logp, beta: float) -> dict:
    """The DPO loss and its diagnostics, from per-row log-probabilities in chosen/rejected order."""
    pc, pr = policy_logp[0::2], policy_logp[1::2]
    rc, rr = ref_logp[0::2], ref_logp[1::2]
    chosen_reward, rejected_reward = beta * (pc - rc), beta * (pr - rr)
    margin = chosen_reward - rejected_reward
    return {"loss": -F.logsigmoid(margin).mean(), "accuracy": (margin > 0).float().mean(),
            "margin": margin.mean(), "chosen_reward": chosen_reward.mean(), "rejected_reward": rejected_reward.mean()}


def lr_multiplier(step: int, total: int, warmup_ratio: float) -> float:
    warm = max(1, round(warmup_ratio * total))
    if step < warm:
        return (step + 1) / warm
    return max(0.0, (total - step) / max(1, total - warm))


def run(cfg: DPOConfig) -> dict:
    info = D.setup()
    cfg.base_checkpoint = str(checkpoint.resolve(cfg.base_checkpoint))  # a run's checkpoints/ means its latest
    device, world, rank, main = info.device, info.world_size, info.rank, info.is_main
    out = Path(cfg.out_dir)
    ckpt_root, metrics_path = out / "checkpoints", out / "metrics.jsonl"
    if main:
        out.mkdir(parents=True, exist_ok=True)
        write_json_atomic(out / "config.json", asdict(cfg))
    D.barrier()
    torch.manual_seed(cfg.seed)

    tok = Track3Tokenizer.load(cfg.tokenizer_dir)
    base_meta = read_json(Path(cfg.base_checkpoint) / "meta.json")
    model = build_model(GPTConfig(**base_meta["config"]), device=device, seed=None, attention_backend=cfg.attention_backend)
    checkpoint.load_weights(cfg.base_checkpoint, model)
    reference = copy.deepcopy(model).eval().requires_grad_(False)  # the SFT model, frozen
    s = cfg.lr_frac
    optimizer = build_optimizer(model, compile=False, embedding_lr=cfg.embedding_lr * s, unembedding_lr=cfg.unembedding_lr * s,
                                matrix_lr=cfg.matrix_lr * s, scalar_lr=cfg.scalar_lr * s, weight_decay=0.0)
    for group in optimizer.param_groups:
        group["initial_lr"] = group["lr"]
        if group["kind"] == "muon":
            group["momentum"] = 0.95

    per_pass = cfg.pairs_per_device * world
    if cfg.pairs_per_step % per_pass:
        raise ValueError(f"pairs_per_step {cfg.pairs_per_step} isn't a multiple of pairs_per_device x processes = {per_pass}")
    accum = cfg.pairs_per_step // per_pass
    train = render_pairs(UltraFeedback(cfg.data_dir, "train_prefs"), tok, cfg.max_pairs, cfg.max_tokens)
    test = render_pairs(UltraFeedback(cfg.data_dir, "test_prefs"), tok, cfg.eval_pairs, cfg.max_tokens)
    num_steps = len(train) // cfg.pairs_per_step

    step, loop = 0, {"train_seconds": 0.0}
    latest = checkpoint.latest(ckpt_root)
    if latest is not None:
        meta, _ = checkpoint.load(latest, model, optimizer)
        step, loop = meta["step"], {**loop, **meta.get("loop", {})}
        D.print0(f"resumed from {latest.name}")
    if main:
        _truncate_metrics(metrics_path, step)
        D.print0(f"DPO from {cfg.base_checkpoint}: {len(train):,} pairs, {num_steps} steps of {cfg.pairs_per_step} pairs "
                 f"({world} processes x {accum} passes x {cfg.pairs_per_device}); beta {cfg.beta}; starting at step {step}")

    def log(record):
        if main:
            with open(metrics_path, "a") as f:
                f.write(json.dumps(record) + "\n")

    def save(at, final=False):
        checkpoint.save(ckpt_root, at, model, optimizer, {"step": at},
                        meta={"loop": loop, "milestone": final, "run": cfg.run, "kind": "dpo",
                              "base_checkpoint": cfg.base_checkpoint}, keep=1)

    @torch.no_grad()
    def evaluate(at):
        sums = torch.zeros(3, device=device, dtype=torch.float64)  # loss, accuracy, pairs
        for i in range(rank * cfg.pairs_per_device, len(test), per_pass):
            batch = test[i : i + cfg.pairs_per_device]
            x, y = collate(batch, tok.bos_id, device)
            r = dpo_loss(sequence_logp(model, x, y), sequence_logp(reference, x, y), cfg.beta)
            sums += torch.tensor([r["loss"].item() * len(batch), r["accuracy"].item() * len(batch), len(batch)],
                                 device=device, dtype=torch.float64)
        if world > 1:
            torch.distributed.all_reduce(sums)
        res = {"step": at, "val_loss": (sums[0] / sums[2]).item(), "val_accuracy": (sums[1] / sums[2]).item()}
        log(res)
        D.print0(f"step {at:5d} | validation: DPO loss {res['val_loss']:.4f}, chosen preferred {res['val_accuracy']:.1%}")
        return res

    watchdog = Watchdog(cfg.stall_seconds, _stall).start()
    started, last_ckpt, stop_reason, val = time.time(), time.time(), "done", None
    while step < num_steps:
        stop = (cfg.max_steps > 0 and step >= cfg.max_steps) or (out / "STOP").exists() or (
            cfg.time_limit_minutes > 0 and time.time() - started > cfg.time_limit_minutes * 60)
        if _any(stop, device):
            stop_reason = "max_steps" if cfg.max_steps > 0 and step >= cfg.max_steps else "stop requested or time limit"
            break
        if cfg.eval_every > 0 and step % cfg.eval_every == 0:
            val = evaluate(step)
            watchdog.ping()
        t0 = time.time()
        lrm = lr_multiplier(step, num_steps, cfg.warmup_ratio)
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * lrm
        stats = torch.zeros(5, device=device)
        for a in range(accum):
            start = step * cfg.pairs_per_step + (a * world + rank) * cfg.pairs_per_device
            x, y = collate(train[start : start + cfg.pairs_per_device], tok.bos_id, device)
            with torch.no_grad():
                ref = sequence_logp(reference, x, y)
            r = dpo_loss(sequence_logp(model, x, y), ref, cfg.beta)
            (r["loss"] / accum).backward()
            stats += torch.stack([r[k].detach() for k in ("loss", "accuracy", "margin", "chosen_reward", "rejected_reward")]) / accum
        optimizer.step()
        model.zero_grad(set_to_none=True)
        dt = time.time() - t0
        loop["train_seconds"] += dt
        loss, acc, margin, cr, rr = (_mean(v, device) for v in stats.tolist())
        watchdog.ping()
        log({"step": step, "loss": loss, "accuracy": acc, "margin": margin, "chosen_reward": cr, "rejected_reward": rr,
             "lrm": lrm, "dt": dt, "cost_usd": loop["train_seconds"] / 3600 * cfg.usd_per_hour})
        if main and step % cfg.log_every == 0:
            D.print0(f"step {step:5d}/{num_steps} | loss {loss:.4f} | chosen preferred {acc:.0%} | margin {margin:+.3f} "
                     f"(chosen {cr:+.3f}, rejected {rr:+.3f}) | lrm {lrm:.2f} | {dt * 1000:.0f} ms")
        step += 1
        if _any(time.time() - last_ckpt > cfg.checkpoint_minutes * 60, device):
            save(step)
            last_ckpt = time.time()
    watchdog.stop()
    finished = step >= num_steps
    save(step, final=finished)
    if cfg.eval_every > 0:
        val = evaluate(step)
    summary = {"run": cfg.run, "step": step, "num_steps": num_steps, "finished": finished, "stop_reason": stop_reason,
               "val_loss": None if val is None else val["val_loss"],
               "val_accuracy": None if val is None else val["val_accuracy"], "pairs": len(train),
               "train_seconds": loop["train_seconds"], "world_size": world,
               "cost_usd_estimate": loop["train_seconds"] / 3600 * cfg.usd_per_hour}
    if main:
        write_json_atomic(out / "summary.json", summary)
        D.print0(f"DPO {stop_reason} at step {step}; validation {summary['val_loss']}, {summary['val_accuracy']}")
    D.cleanup()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="DPO on a Track 3 SFT model (see track3/dpo.py)")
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
    run(DPOConfig.from_dict(d))


if __name__ == "__main__":
    main()
