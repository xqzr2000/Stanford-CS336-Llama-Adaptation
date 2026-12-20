"""Phase 2 tests for multi-process training and checkpoints.

The multi-process tests start two real processes with torchrun on the CPU (gloo
backend), the way the H100 node starts eight with NCCL, and compare them with one
process. They take a few seconds each.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")  # Codespaces: uv run --locked --extra cpu pytest

import numpy as np  # noqa: E402

from track3 import checkpoint  # noqa: E402
from track3.optim import build_optimizer  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import dist_worker  # noqa: E402

WORKER = Path(__file__).parent / "dist_worker.py"


def torchrun(mode: str, out: Path, nproc: int = 2, **args) -> None:
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={nproc}",
           str(WORKER), mode, str(out), json.dumps(args)]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]


def write_token_files(root: Path, n_files=2, docs_per_file=150, bos=511, seed=0) -> list[str]:
    rng = np.random.default_rng(seed)
    paths = []
    for f in range(n_files):
        docs = [np.concatenate([[bos], rng.integers(0, 500, size=rng.integers(5, 90))]) for _ in range(docs_per_file)]
        path = root / f"shard_{f:05d}.bin"
        np.concatenate(docs).astype(np.uint16).tofile(path)
        paths.append(str(path))
    return paths


def test_averages_really_average(tmp_path):
    """gloo's reduce-scatter with AVG returns sums; our helpers must still average."""
    torchrun("average", tmp_path)
    got = json.loads((tmp_path / "average.json").read_text())
    expected = [1.5, 3.0, 4.5, 6.0]  # mean of [1,2,3,4] and [2,4,6,8]
    assert got["reduce_scatter_then_gather"] == expected
    assert got["all_reduce"] == expected


def test_two_processes_match_one(tmp_path):
    """2 processes x 2 micro-batches == 1 process x 4 micro-batches, step after step (up to rounding)."""
    torchrun("steps", tmp_path, steps=3, per_step=4)
    two = torch.load(tmp_path / "weights.pt", weights_only=True)
    one = dist_worker.run_steps(world=1, rank=0, steps=3, per_step=4).state_dict()
    start = dist_worker.small_model().state_dict()
    for name, w in one.items():
        assert not torch.equal(w, start[name]) or name.endswith(("head_gate.weight",)), f"{name} never moved"
        torch.testing.assert_close(two[name], w, rtol=1e-4, atol=1e-5, msg=lambda m: f"{name}: {m}")


def test_resume_across_processes_is_exact(tmp_path):
    """Two processes stop after a checkpoint and resume in a fresh process group: same weights as straight through."""
    files = write_token_files(tmp_path)
    straight, resumed = tmp_path / "straight", tmp_path / "resumed"
    straight.mkdir(); resumed.mkdir()
    common = dict(files=files, bos=511, steps=5)
    torchrun("resume", straight, ckpt=str(tmp_path / "ckpt_a"), **common)
    torchrun("resume", resumed, ckpt=str(tmp_path / "ckpt_b"), stop=3, **common)
    assert checkpoint.latest(tmp_path / "ckpt_b").name == "step_000003"
    torchrun("resume", resumed, ckpt=str(tmp_path / "ckpt_b"), resume=True, **common)
    a = torch.load(straight / "weights.pt", weights_only=True)
    b = torch.load(resumed / "weights.pt", weights_only=True)
    for name in a:
        assert torch.equal(a[name], b[name]), name


# --- checkpoints on one process ---------------------------------------------------------------------


def test_checkpoint_round_trip_latest_and_pruning(tmp_path):
    model = dist_worker.small_model()
    opt = build_optimizer(model, compile=False)
    for step in (10, 20, 30):
        checkpoint.save(tmp_path, step, model, opt, {"step": step}, meta={"milestone": step == 10}, keep=1)
    kept = sorted(p.name for p in tmp_path.glob("step_*"))
    assert kept == ["step_000010", "step_000030"]  # the milestone survives pruning
    assert checkpoint.latest(tmp_path).name == "step_000030"
    assert not list(tmp_path.glob(".tmp_*"))
    other = dist_worker.small_model(seed=5)
    meta, loader_state = checkpoint.load(checkpoint.latest(tmp_path), other, build_optimizer(other, compile=False))
    assert meta["step"] == 30 and loader_state == {"step": 30}
    for (name, a), b in zip(model.state_dict().items(), other.state_dict().values()):
        assert torch.equal(a, b), name


def test_checkpoint_rejects_a_different_model_or_world(tmp_path):
    model = dist_worker.small_model()
    checkpoint.save(tmp_path, 1, model, build_optimizer(model, compile=False), {})
    from track3.model import GPTConfig, build_model

    wider = build_model(GPTConfig(sequence_len=32, vocab_size=512, n_layer=3, n_head=4, n_kv_head=2, n_embd=128,
                                  window_pattern="SL", compute_dtype="float32"))
    with pytest.raises(ValueError, match="config"):
        checkpoint.load(checkpoint.latest(tmp_path), wider)
    meta_path = tmp_path / "step_000001" / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta["world_size"] = 8
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="8 processes"):
        checkpoint.load(checkpoint.latest(tmp_path), model)


def test_interrupted_save_leaves_previous_checkpoint(tmp_path, monkeypatch):
    model = dist_worker.small_model()
    opt = build_optimizer(model, compile=False)
    checkpoint.save(tmp_path, 1, model, opt, {})

    def crash(*args, **kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr(checkpoint.torch, "save", crash)
    with pytest.raises(RuntimeError):
        checkpoint.save(tmp_path, 2, model, opt, {})
    assert checkpoint.latest(tmp_path).name == "step_000001"
    assert not (tmp_path / "step_000002").exists()
