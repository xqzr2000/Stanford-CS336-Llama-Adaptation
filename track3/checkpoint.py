"""Checkpoints that a run can resume from exactly, written so that a crash never leaves a half-written one.

A checkpoint is a directory ``step_000123/`` holding:

    model.pt              the model's weights (written by process 0)
    optim_rank{r}.pt      each process's share of the optimizer state (it is sharded)
    loader_rank{r}.json   each process's data-loader state, buffer included
    meta.json             step, number of processes, model config, and anything else the trainer adds

Every process writes into ``.tmp_step_000123/``; once all have finished, process 0
renames it to ``step_000123/`` and rewrites ``LATEST``. A directory rename is
atomic, so a reader (or a resume after a crash) sees either a complete checkpoint
or none: this is the fix for ApexLM's half-written files (docs/Track3-Research.md),
applied to whole checkpoints. Old checkpoints beyond ``keep`` are deleted, except
those listed in ``meta["milestone"]``.

Resuming needs the same number of processes, because the optimizer state is
sharded by process; ``load`` checks this.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import torch

from track3 import distributed as D
from track3.atomic import atomic_path, read_json, write_json_atomic

LATEST = "LATEST"


def _name(step: int) -> str:
    return f"step_{step:06d}"


def save(root: str | os.PathLike, step: int, model, optimizer, loader_state: dict, meta: dict | None = None,
         keep: int = 2) -> Path:
    """Save a checkpoint from every process. Call it on all processes at the same step."""
    root = Path(root)
    rank, world = D.rank(), D.world_size()
    tmp, final = root / f".tmp_{_name(step)}", root / _name(step)
    if rank == 0:
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
    D.barrier()
    with atomic_path(tmp / f"optim_rank{rank}.pt") as p:
        torch.save(optimizer.state_dict(), p)
    write_json_atomic(tmp / f"loader_rank{rank}.json", loader_state)
    if rank == 0:
        with atomic_path(tmp / "model.pt") as p:
            torch.save(model.state_dict(), p)
        write_json_atomic(tmp / "meta.json", {**(meta or {}), "step": step, "world_size": world,
                                              "config": model.config.to_dict()})
    D.barrier()
    if rank == 0:
        if final.exists():
            shutil.rmtree(final)
        os.replace(tmp, final)
        with atomic_path(root / LATEST) as p:
            p.write_text(final.name + "\n")
        _prune(root, keep)
    D.barrier()
    return final


def _prune(root: Path, keep: int) -> None:
    ckpts = sorted(p for p in root.glob("step_*") if p.is_dir())
    for p in ckpts[:-keep] if keep > 0 else []:
        meta = p / "meta.json"
        if meta.exists() and read_json(meta).get("milestone"):
            continue
        shutil.rmtree(p)


def latest(root: str | os.PathLike) -> Path | None:
    """The newest complete checkpoint under ``root``, or None."""
    root = Path(root)
    pointer = root / LATEST
    if pointer.exists():
        path = root / pointer.read_text().strip()
        if (path / "meta.json").exists():
            return path
    ckpts = sorted(p for p in root.glob("step_*") if (p / "meta.json").exists())
    return ckpts[-1] if ckpts else None


def load(path: str | os.PathLike, model, optimizer=None) -> tuple[dict, dict]:
    """Restore weights (and this process's optimizer state). Returns (meta, this process's loader state)."""
    path = Path(path)
    meta = read_json(path / "meta.json")
    rank, world = D.rank(), D.world_size()
    if meta["world_size"] != world:
        raise ValueError(f"checkpoint was written by {meta['world_size']} processes; this run has {world}")
    if meta["config"] != model.config.to_dict():
        raise ValueError(f"checkpoint's model config differs:\n{json.dumps(meta['config'])}\n{json.dumps(model.config.to_dict())}")
    device = next(model.parameters()).device
    model.load_state_dict(torch.load(path / "model.pt", map_location=device, weights_only=True))
    if optimizer is not None:
        optimizer.load_state_dict(torch.load(path / f"optim_rank{rank}.pt", map_location=device, weights_only=True))
    return meta, read_json(path / f"loader_rank{rank}.json")


def load_model(path: str | os.PathLike, device="cpu", attention_backend: str = "sdpa"):
    """The model alone, for evaluation: any number of processes, no optimizer or loader state.

    Returns (model, meta). The model is built from the config saved in the checkpoint.
    """
    from track3.model import GPTConfig, build_model  # here, so checkpoint.py stays light

    path = Path(path)
    meta = read_json(path / "meta.json")
    model = build_model(GPTConfig(**meta["config"]), device=device, seed=None, attention_backend=attention_backend)
    model.load_state_dict(torch.load(path / "model.pt", map_location=device, weights_only=True))
    return model, meta


def load_weights(path: str | os.PathLike, model) -> dict:
    """The weights alone into an existing model (any number of processes). Returns meta."""
    path = Path(path)
    meta = read_json(path / "meta.json")
    if meta["config"] != model.config.to_dict():
        raise ValueError("checkpoint's model config differs from the model's")
    model.load_state_dict(torch.load(path / "model.pt", map_location=next(model.parameters()).device, weights_only=True))
    return meta


def resolve(path: str | os.PathLike) -> Path:
    """A step_* directory as is; a run's checkpoints/ directory as its latest checkpoint."""
    path = Path(path)
    if (path / "meta.json").exists():
        return path
    found = latest(path)
    if found is None:
        raise FileNotFoundError(f"no checkpoint in {path}")
    return found
