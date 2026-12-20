"""Phase 2 part 6a tests: conversations, the chat datasets, the KV cache and engine, ChatCORE.

The default tests use small parquet files in each dataset's layout. Opt-in, with the
real datasets downloaded (``track3.chat_tasks.download_all``, or just the small
splits) and nanochat's code:

    TRACK3_CHAT_DATA=/path/to/chat_data TRACK3_NANOCHAT=/path/to/nanochat pytest -k nanochat

checks that every task gives nanochat's conversations and tokens, and that our
engine and categorical evaluation give nanochat's results on our model.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")  # Codespaces: uv run --locked --extra cpu pytest

from track3 import chat_tasks, checkpoint  # noqa: E402
from track3.attention import KVCache  # noqa: E402
from track3.chat_eval import BASELINES, centered_mean, run_categorical_eval  # noqa: E402
from track3.chat_tasks import (  # noqa: E402
    ARC,
    GSM8K,
    MMLU,
    HumanEval,
    SmolTalk,
    TaskMixture,
    check_chat_data,
    split_files,
)
from track3.conversation import render_conversation, render_for_completion, show_mask  # noqa: E402
from track3.engine import Engine, use_calculator  # noqa: E402
from track3.model import build_model, config_for_depth  # noqa: E402
from track3.optim import build_optimizer  # noqa: E402
from track3.tokenizer import Track3Tokenizer  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from chat_fixtures import make_hub  # noqa: E402
from trainer_fixtures import TOKENIZER_DIR  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TOK = Track3Tokenizer.load(TOKENIZER_DIR)
S = TOK.special_ids


@pytest.fixture
def hub(tmp_path, monkeypatch):
    hub, record = make_hub(tmp_path)
    monkeypatch.setattr(chat_tasks, "RECORD", record)
    monkeypatch.setattr(chat_tasks, "HF", hub.as_uri())
    return tmp_path / "data"


def noisy_model(depth=4, sequence_len=512, head_gate=False, seed=0):
    """A small model with every weight nudged off its initial value, so every path matters."""
    m = build_model(config_for_depth(depth, head_dim=64, sequence_len=sequence_len, compute_dtype="float32",
                                     head_gate=head_gate), seed=seed)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn(p.shape, generator=g) * 0.02)
    return m


# --- conversations ----------------------------------------------------------------------------

def test_only_the_assistants_tokens_are_trained_on():
    conv = {"messages": [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "What is 12 times 3?"},
        {"role": "assistant", "content": [{"type": "text", "text": "It is "},
                                          {"type": "python", "text": "12*3"},
                                          {"type": "python_output", "text": "36"},
                                          {"type": "text", "text": "36."}]},
    ]}
    ids, mask = render_conversation(TOK, conv)
    assert ids[0] == TOK.bos_id and ids[1] == S["<|user_start|>"]
    assert TOK.decode(ids).startswith("<|bos|><|user_start|>Be brief.\n\nWhat is 12 times 3?<|user_end|>")
    assert show_mask(TOK, ids, mask).endswith(
        "<|assistant_start|>[[It is <|python_start|>12*3<|python_end|>]]<|output_start|>36<|output_end|>"
        "[[36.<|assistant_end|>]]")
    trained = [i for i, m in zip(ids, mask) if m]
    assert S["<|assistant_end|>"] in trained and S["<|assistant_start|>"] not in trained
    assert sum(mask[: ids.index(S["<|user_end|>"]) + 1]) == 0  # nothing of the user's turn


def test_render_for_completion_primes_the_assistant():
    conv = {"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello."}]}
    ids = render_for_completion(TOK, conv)
    assert ids[-1] == S["<|assistant_start|>"] and S["<|assistant_end|>"] not in ids
    assert ids[:-1] == render_conversation(TOK, {"messages": conv["messages"][:1]})[0]


def test_roles_must_alternate():
    with pytest.raises(AssertionError):
        render_conversation(TOK, {"messages": [{"role": "assistant", "content": "Hi"}]})


# --- datasets ---------------------------------------------------------------------------------

def test_tasks_read_their_datasets(hub):
    smol = SmolTalk(hub, "train")
    assert len(smol) == 6 and smol[0]["messages"][0]["role"] == "system"
    mmlu = MMLU(hub, "all", "test")
    q = mmlu[0]
    assert q["letters"] == ("A", "B", "C", "D") and q["messages"][1]["content"] == "B"
    assert "=A\n" in q["messages"][0]["content"] and q["messages"][0]["content"].endswith("letter of the correct answer.")
    assert mmlu.evaluate(q, "B") and not mmlu.evaluate(q, "C")
    gsm = GSM8K(hub, "main", "test")
    parts = gsm[0]["messages"][1]["content"]
    assert [p["type"] for p in parts] == ["text", "python", "python_output", "text"]
    assert parts[1]["text"] == "12*3" and parts[2]["text"] == "36"
    assert gsm.evaluate(gsm[0], "so #### 36") == 1 and gsm.evaluate(gsm[0], "#### 35") == 0
    arc = ARC(hub, "ARC-Easy", "test")
    assert arc[0]["letters"] == ["A", "B", "C", "D"]
    he = HumanEval(hub)
    assert he.evaluate(he[0], "```python\ndef add(a, b):\n    return a + b\n```")
    assert not he.evaluate(he[0], "def add(a, b):\n    return a - b")


def test_mixture_is_shuffled_the_same_way_every_time(hub):
    a = TaskMixture([SmolTalk(hub, "train"), GSM8K(hub, "main", "train"), GSM8K(hub, "main", "train")])
    b = TaskMixture([SmolTalk(hub, "train"), GSM8K(hub, "main", "train"), GSM8K(hub, "main", "train")])
    assert len(a) == 6 + 4 + 4 and [a[i] for i in range(len(a))] == [b[i] for i in range(len(b))]


def test_downloads_are_checked(hub, monkeypatch, tmp_path):
    paths = split_files(hub, "openai/gsm8k", "main", "test")
    assert paths[0].exists()  # downloaded from the fake hub and checked
    assert not [p for p in check_chat_data(hub) if "gsm8k/main/test/" in p]
    # a source that changed since it was recorded is refused, and nothing is left behind
    src = tmp_path / "hub" / "cais/mmlu" / "resolve" / ("0" * 40) / "all/test/0000.parquet"
    src.write_bytes(src.read_bytes()[:-1] + b"x")
    with pytest.raises(RuntimeError, match="SHA-256 differs"):
        split_files(hub, "cais/mmlu", "all", "test")
    assert not (hub / "cais--mmlu" / "all/test/0000.parquet").exists()
    # a local file of the wrong size is refused; check_chat_data reports what's missing or changed
    paths[0].write_bytes(b"short")
    with pytest.raises(RuntimeError, match="bytes, recorded"):
        split_files(hub, "openai/gsm8k", "main", "test")
    assert any("gsm8k/main/test/" in p and "differs" in p for p in check_chat_data(hub))


# --- the calculator, the KV cache, the engine ---------------------------------------------------

def test_calculator_allows_arithmetic_and_count_only():
    assert use_calculator("12*3") == 36 and use_calculator("1,000 + 1") == 1001
    assert use_calculator("'strawberry'.count('r')") == 3
    for bad in ("2**100", "__import__('os')", "open('x')", "'a'.upper()", "1/0"):
        assert use_calculator(bad) is None


@pytest.mark.parametrize("head_gate", [False, True])
def test_kv_cache_gives_the_full_forwards_logits(head_gate):
    m = noisy_model(head_gate=head_gate)
    assert min(m.windows) < 300  # short windows are exercised
    seq = torch.randint(0, 32000, (2, 300), generator=torch.Generator().manual_seed(1))
    full = m(seq)
    kv = KVCache(2, m.config.n_kv_head, 300, m.config.head_dim, m.config.n_layer, "cpu", torch.float32)
    steps = [m(seq[:, :150], kv_cache=kv), m(seq[:, 150:170], kv_cache=kv)]  # a prompt, then a second chunk
    steps += [m(seq[:, t : t + 1], kv_cache=kv) for t in range(170, 300)]  # then one token at a time
    assert (torch.cat(steps, 1) - full).abs().max().item() < 1e-4


def test_engine_greedy_matches_simple_generation():
    m = noisy_model()
    prompt = [TOK.bos_id, *TOK.encode("The quick brown fox jumps over the lazy dog")]
    reference = list(m.generate(prompt, 50, temperature=0.0))
    results, masks = Engine(m, TOK).generate_batch(prompt, num_samples=3, max_tokens=50, temperature=0.0)
    for r, k in zip(results, masks):
        assert r[len(prompt):] == reference[: len(r) - len(prompt)] and all(k[len(prompt):])
    sampled, _ = Engine(m, TOK).generate_batch(prompt, num_samples=3, max_tokens=20, temperature=1.0, seed=3)
    again, _ = Engine(m, TOK).generate_batch(prompt, num_samples=3, max_tokens=20, temperature=1.0, seed=3)
    assert sampled == again and len({tuple(s) for s in sampled}) > 1  # seeded, and rows differ


class Scripted(torch.nn.Module):
    """Writes a fixed reply token by token: 'calls the calculator on 12*3, then says done'."""

    def __init__(self):
        super().__init__()
        self.config = config_for_depth(2, head_dim=64, sequence_len=64, compute_dtype="float32")
        self.wte = torch.nn.Embedding(1, 1)
        e = TOK.encode
        self.next = {S["<|assistant_start|>"]: S["<|python_start|>"], S["<|python_start|>"]: e("12")[0],
                     e("12")[0]: e("*")[0], e("*")[0]: e("3")[0], e("3")[0]: S["<|python_end|>"],
                     S["<|output_end|>"]: e(" done")[0], e(" done")[0]: S["<|assistant_end|>"]}

    def forward(self, idx, kv_cache=None):
        logits = torch.zeros(*idx.shape, TOK.vocab_size)
        for b in range(idx.shape[0]):
            logits[b, -1, self.next.get(int(idx[b, -1]), S["<|assistant_end|>"])] = 30.0
        kv_cache.advance(idx.shape[1])
        return logits


def test_engine_runs_the_calculator_and_masks_its_output():
    prompt = render_for_completion(TOK, {"messages": [{"role": "user", "content": "12*3?"},
                                                      {"role": "assistant", "content": ""}]})
    (out,), (mask,) = Engine(Scripted(), TOK).generate_batch(prompt, max_tokens=20, temperature=0.0)
    reply, reply_mask = out[len(prompt):], mask[len(prompt):]
    assert TOK.decode(reply) == "<|python_start|>12*3<|python_end|><|output_start|>36<|output_end|> done"
    assert reply_mask == [1, 1, 1, 1, 1, 0, 0, 0, 1]  # the result was written by Python, not sampled


# --- ChatCORE ---------------------------------------------------------------------------------

class AlwaysB(torch.nn.Module):
    def forward(self, idx):
        logits = torch.zeros(*idx.shape, TOK.vocab_size)
        logits[..., TOK.encode("B")[0]] = 1.0
        return logits

    @property
    def wte(self):
        return types.SimpleNamespace(weight=torch.zeros(1))


def test_categorical_eval_reads_the_letter_logits(hub):
    arc = ARC(hub, "ARC-Easy", "test")
    golds = [arc[i]["messages"][1]["content"] for i in range(len(arc))]
    assert run_categorical_eval(arc, TOK, AlwaysB(), batch_size=3) == golds.count("B") / len(golds)


def test_chatcore_centres_on_chance():
    results = {"ARC-Easy": 0.25, "ARC-Challenge": 1.0, "MMLU": 0.625, "GSM8K": 0.5, "HumanEval": 0.0}
    assert BASELINES["MMLU"] == 0.25 and BASELINES["GSM8K"] == 0.0
    assert centered_mean(results, ["ARC-Easy", "ARC-Challenge", "MMLU"]) == pytest.approx((0 + 1 + 0.5) / 3)
    assert centered_mean(results, list(results)) == pytest.approx((0 + 1 + 0.5 + 0.5 + 0) / 5)


def _chat_cli(tmp_path, hub_root, ckpt, out, nproc):
    launcher = [sys.executable] if nproc == 1 else [sys.executable, "-m", "torch.distributed.run", "--standalone",
                                                     f"--nproc_per_node={nproc}"]
    cmd = [*launcher, str(Path(__file__).parent / "chat_worker.py"), str(tmp_path / "chat_data.json"),
           (tmp_path / "hub").as_uri(), "--", "--checkpoint", str(ckpt), "--tokenizer", str(TOKENIZER_DIR),
           "--data", str(hub_root), "--tasks", "ARC-Easy,ARC-Challenge,MMLU,GSM8K,HumanEval",
           "--batch-size", "3", "--max-new-tokens", "8", "--out", str(out)]
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600, cwd=ROOT, env=env)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return json.loads(out.read_text())


def test_chatcore_cli_two_processes_match_one(tmp_path, hub):
    m = noisy_model(depth=2, sequence_len=256)
    ckpt = checkpoint.save(tmp_path / "ckpts", 3, m, build_optimizer(m, compile=False), {})
    one = _chat_cli(tmp_path, hub, ckpt, tmp_path / "one.json", 1)
    two = _chat_cli(tmp_path, hub, ckpt, tmp_path / "two.json", 2)
    assert one["results"] == two["results"] and set(one["results"]) == set(BASELINES)
    assert math.isfinite(one["chatcore"]) and one["chatcore"] == two["chatcore"]


# --- against nanochat, on the real datasets (opt-in) -----------------------------------------

DATA = os.environ.get("TRACK3_CHAT_DATA")
NANOCHAT = os.environ.get("TRACK3_NANOCHAT")


@pytest.mark.skipif(not DATA, reason="set TRACK3_CHAT_DATA to a directory of downloaded chat datasets")
def test_real_chat_data_matches_the_record():
    assert not [p for p in check_chat_data(DATA) if "differs" in p]


@pytest.mark.skipif(not (DATA and NANOCHAT), reason="set TRACK3_CHAT_DATA and TRACK3_NANOCHAT (nanochat at 92d63d4)")
def test_tasks_rendering_engine_and_categorical_eval_match_nanochat(tmp_path, monkeypatch):
    # nanochat reads its datasets from NANOCHAT_BASE_DIR/task_data; point it at the same files
    base = tmp_path / "nanochat"
    record = json.loads(chat_tasks.RECORD.read_text())["splits"]
    available = []
    for key, rec in record.items():
        repo, subset, split = key.split("|")
        src = [Path(DATA) / repo.replace("/", "--") / f["path"] for f in rec["files"]]
        if not all(p.exists() for p in src):
            continue
        d = base / "task_data" / repo.replace("/", "--") / subset / split
        d.mkdir(parents=True)
        for i, p in enumerate(src):
            (d / f"{i:05d}.parquet").symlink_to(p)
        (d / "manifest.json").write_text(json.dumps([f"{i:05d}.parquet" for i in range(len(src))]))
        available.append(key)
    monkeypatch.setenv("NANOCHAT_BASE_DIR", str(base))
    monkeypatch.setenv("NANOCHAT_DTYPE", "float32")
    for name in ("rustbpe", "tiktoken"):  # nanochat's tokenizer libraries; only its pure-Python methods are used
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name) or types.ModuleType(name))
    sys.path.insert(0, NANOCHAT)
    import scripts.chat_eval as NE
    from nanochat.engine import Engine as NEngine
    from nanochat.tokenizer import RustBPETokenizer
    from tasks import arc as narc, gsm8k as ngsm, humaneval as nhe, mmlu as nmmlu, smoltalk as nsmol

    class Adapter:  # nanochat's tokenizer interface over ours
        def encode(self, t):
            return TOK.encode(t)

        def decode(self, ids):
            return TOK.decode(ids)

        def encode_special(self, s):
            return S[s]

        def get_bos_token_id(self):
            return TOK.bos_id

        def render_conversation(self, c, max_tokens=2048):
            return RustBPETokenizer.render_conversation(self, c, max_tokens)

        def render_for_completion(self, c):
            return RustBPETokenizer.render_for_completion(self, c)

    a = Adapter()
    pairs = {
        "HuggingFaceTB/smol-smoltalk|default|test": (lambda: SmolTalk(DATA, "test"), lambda: nsmol.SmolTalk(split="test")),
        "cais/mmlu|all|auxiliary_train": (lambda: MMLU(DATA, "all", "auxiliary_train"),
                                          lambda: nmmlu.MMLU(subset="all", split="auxiliary_train")),
        "cais/mmlu|all|test": (lambda: MMLU(DATA, "all", "test"), lambda: nmmlu.MMLU(subset="all", split="test")),
        "openai/gsm8k|main|train": (lambda: GSM8K(DATA, "main", "train"), lambda: ngsm.GSM8K(subset="main", split="train")),
        "allenai/ai2_arc|ARC-Easy|test": (lambda: ARC(DATA, "ARC-Easy", "test"),
                                          lambda: narc.ARC(subset="ARC-Easy", split="test")),
        "openai/openai_humaneval|openai_humaneval|test": (lambda: HumanEval(DATA), lambda: nhe.HumanEval()),
    }
    for key, (ours_f, theirs_f) in pairs.items():
        if key not in available:
            continue
        ours, theirs = ours_f(), theirs_f()
        assert len(ours) == len(theirs), key
        for i in [*range(30), len(ours) - 1]:
            assert ours[i] == theirs[i], (key, i)
            assert render_conversation(TOK, ours[i]) == RustBPETokenizer.render_conversation(a, theirs[i]), (key, i)
            assert render_for_completion(TOK, ours[i]) == RustBPETokenizer.render_for_completion(a, theirs[i]), (key, i)

    m = noisy_model()
    gsm = GSM8K(DATA, "main", "test")
    for i in range(2):
        prompt = render_for_completion(TOK, gsm[i])
        for temperature in (0.0, 1.0):
            kw = dict(num_samples=3, max_tokens=30, temperature=temperature, top_k=50, seed=7)
            assert Engine(m, TOK).generate_batch(prompt, **kw) == NEngine(m, a).generate_batch(prompt, **kw)
    ours = run_categorical_eval(ARC(DATA, "ARC-Easy", "test"), TOK, m, 8, max_problems=48)
    assert ours == NE.run_categorical_eval(narc.ARC(subset="ARC-Easy", split="test"), a, m, 8, max_problems=48)
