"""Phase 2 part 4 tests: the training loop, its stops, resumes and guards, and bits per byte.

All on the CPU with a 2-layer model and patterned token files, so each run takes
seconds. The multi-process test starts two processes with torchrun, like the
H100 node does with eight.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")  # Codespaces: uv run --locked --extra cpu pytest

from track3.evaluate import bits_per_byte  # noqa: E402
from track3.tokenizer import Track3Tokenizer  # noqa: E402
from track3.trainer import SpikeGuard, TrainConfig, Watchdog, run  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from trainer_fixtures import TOKENIZER_DIR, make_token_dir, tiny_config  # noqa: E402


@pytest.fixture
def tokens(tmp_path):
    make_token_dir(tmp_path / "tokens")
    return tmp_path


def losses(out_dir: Path) -> dict[int, float]:
    lines = [json.loads(ln) for ln in (out_dir / "metrics.jsonl").read_text().splitlines()]
    return {r["step"]: r["loss"] for r in lines if "loss" in r}


def weights(out_dir: Path) -> dict:
    latest = (out_dir / "checkpoints" / "LATEST").read_text().strip()
    return torch.load(out_dir / "checkpoints" / latest / "model.pt", weights_only=True)


def assert_same_weights(a: dict, b: dict) -> None:
    assert a.keys() == b.keys()
    for k in a:
        assert torch.equal(a[k], b[k]), k


def test_token_byte_lengths_add_up_to_utf8_bytes():
    tok = Track3Tokenizer.load(TOKENIZER_DIR)
    lengths = tok.token_byte_lengths()
    for text in ["Hello world, café 🚀 東京 1234567", "tabs\tand\r\nCRLF  spaces", "Ünïcödé — “quotes”"]:
        assert sum(lengths[i] for i in tok.encode(text)) == len(text.encode())
    assert all(lengths[i] == 0 for i in tok.special_ids.values())
    assert min(lengths[: tok.vocab_size - len(tok.special_ids)]) >= 1


def test_bits_per_byte_matches_a_hand_count():
    torch.manual_seed(0)
    V = 8
    token_bytes = torch.tensor([1, 2, 3, 1, 2, 3, 1, 0])  # token 7 is "special": no bytes

    class Fixed(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.logits = torch.randn(V)

        def forward(self, x, y, loss_reduction="mean"):
            logits = self.logits.expand(*y.shape, V)
            return torch.nn.functional.cross_entropy(logits.reshape(-1, V), y.reshape(-1), ignore_index=-1,
                                                     reduction=loss_reduction)

    model = Fixed()
    y = torch.tensor([[0, 1, 7, 2], [5, -1, 3, 7]])
    x = torch.zeros_like(y)
    got = bits_per_byte(model, iter([(x, y)]), 1, token_bytes)
    logp = torch.log_softmax(model.logits, -1)
    kept = [t for t in y.flatten().tolist() if t >= 0 and token_bytes[t] > 0]
    expected = -sum(logp[t].item() for t in kept) / (math.log(2) * sum(token_bytes[t].item() for t in kept))
    assert got == pytest.approx(expected, rel=1e-6)


def test_tiny_run_learns_and_writes_its_records(tokens):
    s = run(TrainConfig.from_dict(tiny_config(tokens)))
    out = tokens / "run"
    assert s["finished"] and s["step"] == 40 and s["stop_reason"] == "done" and s["rollbacks"] == 0
    assert s["tokens"] == 40 * 512
    L = losses(out)
    assert sorted(L) == list(range(40))
    assert L[0] == pytest.approx(math.log(32768), abs=0.1)  # starts at chance
    assert sum(L[k] for k in range(35, 40)) / 5 < 0.5 * L[0]
    vals = [json.loads(ln)["val_bpb"] for ln in (out / "metrics.jsonl").read_text().splitlines() if "val_bpb" in ln]
    assert len(vals) == 2 and vals[1] < vals[0]
    assert json.loads((out / "summary.json").read_text())["val_bpb"] == vals[1]
    assert json.loads((out / "config.json").read_text())["depth"] == 2


def test_stopping_and_resuming_changes_nothing(tmp_path):
    make_token_dir(tmp_path / "tokens")
    straight = tiny_config(tmp_path, out_dir=str(tmp_path / "straight"))
    run(TrainConfig.from_dict(straight))

    split = tiny_config(tmp_path, out_dir=str(tmp_path / "split"))
    first = run(TrainConfig.from_dict({**split, "max_steps": 15}))
    assert first["step"] == 15 and not first["finished"] and first["stop_reason"] == "max_steps"
    second = run(TrainConfig.from_dict(split))
    assert second["finished"] and second["step"] == 40

    assert losses(tmp_path / "straight") == losses(tmp_path / "split")
    assert_same_weights(weights(tmp_path / "straight"), weights(tmp_path / "split"))


def test_stop_file_stops_with_a_checkpoint(tokens):
    cfg = tiny_config(tokens)
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True)
    (out / "STOP").touch()
    s = run(TrainConfig.from_dict(cfg))
    assert s["step"] == 0 and not s["finished"] and s["stop_reason"] == "stop requested or time limit"
    assert (out / "checkpoints" / "LATEST").exists()
    (out / "STOP").unlink()
    assert run(TrainConfig.from_dict(cfg))["finished"]


def test_spike_guard_rolls_back_and_recovers(tokens):
    cfg = tiny_config(tokens, debug_nan_step=12, milestones=[10])
    s = run(TrainConfig.from_dict(cfg))
    assert s["finished"] and s["rollbacks"] == 1
    lines = [json.loads(ln) for ln in (tokens / "run" / "metrics.jsonl").read_text().splitlines()]
    assert any(r.get("event") == "rollback" and r["step"] == 10 for r in lines)
    assert all(math.isfinite(r["loss"]) for r in lines if "loss" in r)
    assert math.isfinite(s["val_bpb"])


def test_spike_guard_gives_up_after_max_rollbacks(tokens):
    s = run(TrainConfig.from_dict(tiny_config(tokens, debug_nan_step=5, max_rollbacks=0)))
    assert not s["finished"] and s["stop_reason"] == "spike guard: too many rollbacks" and s["step"] == 5


def test_config_rejects_unknown_keys(tokens):
    with pytest.raises(ValueError, match="unknown config keys"):
        TrainConfig.from_dict({**tiny_config(tokens), "lerning_rate": 1})


def test_spike_guard_rule():
    g = SpikeGuard(factor=3.0, patience=3, warmup=5)
    assert not any(g.bad(i, 4.0) for i in range(10))
    assert [g.bad(10 + i, 13.0) for i in range(3)] == [False, False, True]  # three in a row above 3 x 4.0
    g.reset()
    assert not any(g.bad(i, 4.0) for i in range(10))
    assert not g.bad(10, 13.0) and not g.bad(11, 4.0) and not g.bad(12, 13.0)  # not in a row
    assert g.ema == pytest.approx(4.0)  # high losses stayed out of the average
    assert g.bad(13, float("nan"))
    assert not SpikeGuard(3.0, 3, warmup=50).bad(1, 30.0)  # early steps only check for NaN


def test_watchdog_fires_only_without_pings():
    fired = []
    dog = Watchdog(0.4, lambda: fired.append(time.monotonic())).start()
    for _ in range(6):
        time.sleep(0.1)
        dog.ping()
    assert not fired
    time.sleep(1.0)
    assert fired
    dog.stop()


def torchrun_trainer(cfg: dict, path: Path, nproc: int = 2) -> None:
    path.write_text(json.dumps(cfg))
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={nproc}",
           "-m", "track3.trainer", "--config", str(path)]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600, cwd=Path(__file__).parents[1])
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]


def test_two_processes_resume_exactly(tmp_path):
    """The same run with 2 processes, straight through and stopped/resumed, ends identical."""
    make_token_dir(tmp_path / "tokens")
    base = {"num_iterations": 20, "eval_every": 10}
    straight = tiny_config(tmp_path, out_dir=str(tmp_path / "straight"), **base)
    torchrun_trainer(straight, tmp_path / "straight.json")
    split = tiny_config(tmp_path, out_dir=str(tmp_path / "split"), **base)
    torchrun_trainer({**split, "max_steps": 7}, tmp_path / "split1.json")
    torchrun_trainer(split, tmp_path / "split2.json")

    summary = json.loads((tmp_path / "split" / "summary.json").read_text())
    assert summary["finished"] and summary["world_size"] == 2
    assert losses(tmp_path / "straight") == losses(tmp_path / "split")
    assert_same_weights(weights(tmp_path / "straight"), weights(tmp_path / "split"))
