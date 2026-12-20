"""Phase 2 part 6b tests: SFT, DPO, the float16 export and the chat helper.

Everything runs on the CPU with small parquet files in each dataset's layout
(tests/chat_fixtures.py) and a 2-layer model. The SFT loader is checked against a
line-by-line transcription of nanochat's ``sft_data_generator_bos_bestfit``.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")  # Codespaces: uv run --locked --extra cpu pytest

from track3 import chat_tasks, checkpoint  # noqa: E402
from track3.chat import Chat  # noqa: E402
from track3.chat_tasks import GSM8K, MMLU, SmolTalk, TaskMixture, UltraFeedback  # noqa: E402
from track3.config import DPOConfig, SFTConfig  # noqa: E402
from track3.conversation import render_conversation  # noqa: E402
from track3.dpo import collate, dpo_loss, render_pairs, sequence_logp  # noqa: E402
from track3.export import export, load_exported  # noqa: E402
from track3.model import build_model, config_for_depth  # noqa: E402
from track3.optim import build_optimizer  # noqa: E402
from track3.sft import SFTLoader, lr_multiplier, muon_momentum  # noqa: E402
from track3.tokenizer import Track3Tokenizer  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from chat_fixtures import make_hub  # noqa: E402
from trainer_fixtures import TOKENIZER_DIR  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TOK = Track3Tokenizer.load(TOKENIZER_DIR)


@pytest.fixture
def hub(tmp_path, monkeypatch):
    hub, record = make_hub(tmp_path)
    monkeypatch.setattr(chat_tasks, "RECORD", record)
    monkeypatch.setattr(chat_tasks, "HF", hub.as_uri())
    return tmp_path / "data"


def base_checkpoint(root: Path, sequence_len=64, steps=0) -> Path:
    """A tiny 'base model' checkpoint, with optimizer state, like the trainer writes."""
    m = build_model(config_for_depth(2, head_dim=64, sequence_len=sequence_len, compute_dtype="float32"), seed=0)
    opt = build_optimizer(m, compile=False)
    x = torch.randint(0, 1000, (2, sequence_len))
    for _ in range(steps or 1):  # one step so the optimizer has momentum to warm-start from
        m(x, torch.roll(x, -1, 1)).backward()
        opt.step()
        m.zero_grad(set_to_none=True)
    return checkpoint.save(root / "base" / "checkpoints", 7, m, opt, {})


def sft_config(tmp_path, hub, **over) -> SFTConfig:
    d = dict(base_checkpoint=str(base_checkpoint(tmp_path)), tokenizer_dir=str(TOKENIZER_DIR), data_dir=str(hub),
             out_dir=str(tmp_path / "sft"), device_batch_size=2, total_batch_size=128, num_iterations=12,
             eval_every=6, eval_tokens=256, chatcore_every=12, chatcore_max_cat=4, chatcore_max_sample=1,
             chatcore_max_new_tokens=4, log_every=100, stall_seconds=0, mmlu_epochs=1, gsm8k_epochs=1)
    d.update(over)
    return SFTConfig(**d)


# --- the SFT loader ---------------------------------------------------------------------------

def nanochat_sft_rows(conversations, B, T, rank, world, n_batches, buffer_size=100):
    """nanochat's sft_data_generator_bos_bestfit, transcribed (scripts/chat_sft.py at 92d63d4)."""
    size, capacity, bos = len(conversations), T + 1, TOK.bos_id
    buf, cursor, consumed, out = [], rank, rank, []
    for _ in range(n_batches):
        rows, mask_rows, lengths = [], [], []
        for _ in range(B):
            row, mrow, padded = [], [], False
            while len(row) < capacity:
                while len(buf) < buffer_size:
                    ids, mask = render_conversation(TOK, conversations[cursor], max_tokens=T)
                    buf.append((ids, mask))
                    cursor += world
                    if cursor >= size:
                        cursor %= size
                remaining = capacity - len(row)
                best_idx, best_len = -1, 0
                for i, (conv, _) in enumerate(buf):
                    if len(conv) <= remaining and len(conv) > best_len:
                        best_idx, best_len = i, len(conv)
                if best_idx >= 0:
                    conv, cmask = buf.pop(best_idx)
                    row.extend(conv)
                    mrow.extend(cmask)
                    consumed += world
                else:
                    content_len = len(row)
                    row.extend([bos] * remaining)
                    mrow.extend([0] * remaining)
                    padded = True
                    break
            lengths.append(content_len if padded else capacity)
            rows.append(row[:capacity])
            mask_rows.append(mrow[:capacity])
        batch = torch.tensor(rows)
        x, y = batch[:, :-1], batch[:, 1:].clone()
        y[torch.tensor(mask_rows)[:, 1:] == 0] = -1
        for i, n in enumerate(lengths):
            if n < capacity:
                y[i, n - 1 :] = -1
        out.append((x, y, consumed))
    return out


def mixture(hub):
    return TaskMixture([SmolTalk(hub, "train"), MMLU(hub, "all", "auxiliary_train"), GSM8K(hub, "main", "train")])


@pytest.mark.parametrize("rank,world", [(0, 1), (1, 2)])
def test_sft_loader_is_nanochats(hub, rank, world):
    data = mixture(hub)
    loader = SFTLoader(data, TOK, B=3, T=48, rank=rank, world_size=world, buffer_size=5)
    for x, y, consumed in nanochat_sft_rows(data, 3, 48, rank, world, 6, buffer_size=5):
        a, b = loader.next_batch()
        assert torch.equal(a, x) and torch.equal(b, y)
        assert loader.consumed == consumed


def test_sft_rows_hold_whole_conversations_and_train_on_the_assistant_only(hub):
    data = mixture(hub)
    x, y = SFTLoader(data, TOK, B=4, T=96, buffer_size=6).next_batch()
    assert (x[:, 0] == TOK.bos_id).all()
    rendered = {tuple(render_conversation(TOK, data[i], max_tokens=96)[0]) for i in range(len(data))}
    s = TOK.special_ids
    for row, tgt in zip(x.tolist(), y.tolist()):
        starts = [i for i, t in enumerate(row) if t == TOK.bos_id and (i + 1 < len(row) and row[i + 1] == s["<|user_start|>"])]
        for a, b in zip(starts, [*starts[1:], None]):
            piece = row[a:b] if b else row[a:]
            assert any(tuple(piece[: len(r)]) == r for r in rendered)  # a whole conversation, never a cut one
        trained = [t for t in tgt if t >= 0]
        assert s["<|user_start|>"] not in trained and s["<|assistant_start|>"] not in trained
        assert s["<|assistant_end|>"] in trained


def test_sft_loader_resumes_exactly(hub):
    data = mixture(hub)
    a = SFTLoader(data, TOK, B=2, T=48, buffer_size=5)
    for _ in range(3):
        a.next_batch()
    state = json.loads(json.dumps(a.state_dict()))
    b = SFTLoader(data, TOK, B=2, T=48, buffer_size=5, state=state)
    for _ in range(4):
        (xa, ya), (xb, yb) = a.next_batch(), b.next_batch()
        assert torch.equal(xa, xb) and torch.equal(ya, yb)
    with pytest.raises(ValueError):
        SFTLoader(data, TOK, B=2, T=48, rank=1, world_size=2, state=state)


def test_sft_schedule_is_nanochats():
    cfg = SFTConfig(base_checkpoint="", tokenizer_dir="", data_dir="", out_dir="")
    assert [lr_multiplier(p, cfg) for p in (0.0, 0.5, 0.75, 1.0)] == [1.0, 1.0, 0.5, 0.0]
    assert muon_momentum(0) == 0.85 and muon_momentum(150) == pytest.approx(0.90) and muon_momentum(600) == 0.95


# --- SFT runs ---------------------------------------------------------------------------------

def losses(out: Path) -> dict:
    return {r["step"]: r["loss"] for r in map(json.loads, (out / "metrics.jsonl").read_text().splitlines()) if "loss" in r}


def test_sft_runs_and_warm_starts_from_the_base(hub, tmp_path):
    from track3.sft import run

    cfg = sft_config(tmp_path, hub)
    s = run(cfg)
    # one pass over the 18-conversation mix ends the run (nanochat's rule), before the 12 steps asked for
    assert s["finished"] and 6 < s["step"] <= 12
    assert math.isfinite(s["val_bpb"]) and s["chatcore"] is not None
    L = losses(Path(cfg.out_dir))
    assert sum(L[k] for k in (4, 5, 6)) < sum(L[k] for k in (0, 1, 2))  # learns the tiny chats
    meta = json.loads((checkpoint.latest(Path(cfg.out_dir) / "checkpoints") / "meta.json").read_text())
    assert meta["kind"] == "sft" and meta["base_checkpoint"] == cfg.base_checkpoint


def test_sft_starts_with_the_base_momentum_and_fresh_learning_rates(hub, tmp_path):
    from track3.sft import run

    cfg = sft_config(tmp_path, hub, num_iterations=1, eval_every=0, chatcore_every=-1)
    base_opt = torch.load(Path(cfg.base_checkpoint) / "optim_rank0.pt", weights_only=True)
    assert base_opt["state"]  # the base run left momentum to warm-start from
    captured = {}
    import track3.sft as sft

    real = sft.build_optimizer

    def spy(model, **kw):
        opt = real(model, **kw)
        captured["opt"] = opt
        return opt

    sft.build_optimizer = spy
    try:
        run(cfg)
    finally:
        sft.build_optimizer = real
    groups = captured["opt"].param_groups
    fresh = [g["lr"] for g in real(build_model(config_for_depth(2, head_dim=64, sequence_len=64,
                                                                compute_dtype="float32"), seed=0),
                                   compile=False, weight_decay=0.0).param_groups]
    assert [g["initial_lr"] for g in groups] == pytest.approx([0.8 * lr for lr in fresh])


def test_sft_stops_and_resumes_exactly(hub, tmp_path):
    from track3.sft import run

    straight = sft_config(tmp_path, hub, out_dir=str(tmp_path / "straight"), chatcore_every=-1)
    run(straight)
    split = sft_config(tmp_path, hub, out_dir=str(tmp_path / "split"), chatcore_every=-1,
                       base_checkpoint=straight.base_checkpoint)
    first = run(SFTConfig(**{**split.__dict__, "max_steps": 5}))
    assert first["stop_reason"] == "max_steps" and first["step"] == 5
    run(split)
    assert losses(Path(straight.out_dir)) == losses(Path(split.out_dir))


def torchrun_module(module, cfg, tmp_path, name, nproc=2):
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(cfg.__dict__))
    cmd = [sys.executable, str(Path(__file__).parent / "chat_worker.py"), str(tmp_path / "chat_data.json"),
           (tmp_path / "hub").as_uri(), "--module", module, "--config", str(path)]
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={nproc}", *cmd[1:]]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=900, cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)})
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]


def test_sft_and_dpo_run_on_two_processes(hub, tmp_path):
    base = base_checkpoint(tmp_path)
    # SFT's optimizer state is sharded by process, so its base must come from 2 processes too: start fresh
    sft = sft_config(tmp_path, hub, base_checkpoint=str(base), load_optimizer=False, num_iterations=4,
                     total_batch_size=256, chatcore_every=-1, eval_every=2)
    torchrun_module("track3.sft", sft, tmp_path, "sft")
    assert json.loads((tmp_path / "sft" / "summary.json").read_text())["finished"]
    dpo = DPOConfig(base_checkpoint=str(tmp_path / "sft" / "checkpoints"), tokenizer_dir=str(TOKENIZER_DIR),
                    data_dir=str(hub), out_dir=str(tmp_path / "dpo"), max_pairs=8, pairs_per_device=1,
                    pairs_per_step=4, eval_pairs=4, eval_every=1, stall_seconds=0, max_tokens=64)
    torchrun_module("track3.dpo", dpo, tmp_path, "dpo")
    s = json.loads((tmp_path / "dpo" / "summary.json").read_text())
    assert s["finished"] and s["world_size"] == 2 and s["step"] == 2


# --- DPO --------------------------------------------------------------------------------------

def test_preference_pairs_drop_ties(hub):
    task = UltraFeedback(hub, "train_prefs")
    assert len(task) == 16  # 20 pairs, 4 of them ties
    ex = task[0]
    assert ex["chosen"]["messages"][1]["content"] != ex["rejected"]["messages"][1]["content"]


def test_dpo_loss_matches_the_formula():
    policy = torch.tensor([-10.0, -12.0, -5.0, -4.0])  # chosen, rejected, chosen, rejected
    ref = torch.tensor([-11.0, -11.0, -5.0, -5.0])
    r = dpo_loss(policy, ref, beta=0.1)
    m = torch.tensor([0.1 * ((-10 + 11) - (-12 + 11)), 0.1 * ((-5 + 5) - (-4 + 5))])
    assert r["loss"].item() == pytest.approx((-torch.nn.functional.logsigmoid(m)).mean().item())
    assert r["accuracy"].item() == 0.5 and r["margin"].item() == pytest.approx(m.mean().item())
    same = dpo_loss(ref, ref, beta=0.1)
    assert same["loss"].item() == pytest.approx(math.log(2))  # policy = reference: log 2, no preference yet


def test_sequence_logp_sums_only_the_answer(hub):
    pairs = render_pairs(UltraFeedback(hub, "train_prefs"), TOK, max_pairs=2, max_tokens=64)
    x, y = collate(pairs, TOK.bos_id, "cpu")
    assert x.shape[0] == 4
    m = build_model(config_for_depth(2, head_dim=64, sequence_len=64, compute_dtype="float32"), seed=0)
    with torch.no_grad():
        m.lm_head.weight.normal_(0, 0.05)
        got = sequence_logp(m, x, y)
        logp = torch.log_softmax(m(x), -1)
    for i in range(4):
        keep = y[i] >= 0
        assert keep.sum() == sum(pairs[i // 2][1 if i % 2 == 0 else 3][1:])  # exactly the answer's tokens
        manual = logp[i, keep.nonzero()[:, 0], y[i][keep]].sum()
        assert got[i].item() == pytest.approx(manual.item(), rel=1e-5)


def test_a_dpo_step_raises_the_margin(hub):
    pairs = render_pairs(UltraFeedback(hub, "train_prefs"), TOK, max_pairs=4, max_tokens=64)
    x, y = collate(pairs, TOK.bos_id, "cpu")
    m = build_model(config_for_depth(2, head_dim=64, sequence_len=64, compute_dtype="float32"), seed=0)
    ref = build_model(config_for_depth(2, head_dim=64, sequence_len=64, compute_dtype="float32"), seed=0).requires_grad_(False)
    opt = build_optimizer(m, compile=False, embedding_lr=0.01, unembedding_lr=0.01, matrix_lr=0.002, scalar_lr=0.01)
    with torch.no_grad():
        ref_logp = sequence_logp(ref, x, y)
    before = dpo_loss(sequence_logp(m, x, y), ref_logp, 0.1)["loss"].item()
    for _ in range(3):
        dpo_loss(sequence_logp(m, x, y), ref_logp, 0.1)["loss"].backward()
        opt.step()
        m.zero_grad(set_to_none=True)
    after = dpo_loss(sequence_logp(m, x, y), ref_logp, 0.1)
    assert before == pytest.approx(math.log(2)) and after["loss"].item() < before and after["margin"].item() > 0


# --- export and chat --------------------------------------------------------------------------

def test_export_is_float16_checked_and_close(tmp_path):
    ckpt = base_checkpoint(tmp_path, steps=3)
    out = export(ckpt.parent, TOKENIZER_DIR, tmp_path / "export")
    assert (out / "README.md").read_text().count("CC BY-NC 4.0") >= 1
    m16, tok = load_exported(out, device="cpu")
    assert all(p.dtype == torch.float16 for p in m16.parameters()) and m16.config.compute_dtype == "float16"
    m32, _ = checkpoint.load_model(ckpt)
    x = torch.randint(0, 1000, (1, 48))
    with torch.no_grad():
        assert (m16(x) - m32(x)).abs().max().item() < 0.05
    data = bytearray((out / "model.pt").read_bytes())
    data[len(data) // 2] ^= 0xFF  # one damaged byte
    (out / "model.pt").write_bytes(bytes(data))
    with pytest.raises(RuntimeError, match="SHA-256"):
        load_exported(out, device="cpu")


def test_chat_keeps_the_conversation(tmp_path):
    m, _ = checkpoint.load_model(base_checkpoint(tmp_path))
    chat = Chat(m, TOK, system="Be brief.")
    first = chat.ask("Hello!", max_tokens=5)
    chat.ask("And again?", max_tokens=5)
    assert [x["role"] for x in chat.messages] == ["system", "user", "assistant", "user", "assistant"]
    assert chat.messages[2]["content"] == first
    prompt = TOK.decode(chat.prompt_tokens())
    assert prompt.startswith("<|bos|><|user_start|>Be brief.\n\nHello!<|user_end|><|assistant_start|>")
    assert prompt.endswith("<|assistant_start|>")
    chat.reset()
    assert chat.messages == [{"role": "system", "content": "Be brief."}]
