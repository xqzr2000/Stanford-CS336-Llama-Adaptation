"""Phase 2 part 5 tests: CORE, the score Track 3 is judged by.

The default tests use a small bundle with one task of each kind and models whose
answers are known in advance. Two opt-in tests use nanochat's real bundle:

    TRACK3_CORE_BUNDLE=/path/to/eval_bundle                  the recorded checksums match
    TRACK3_CORE_BUNDLE=... TRACK3_NANOCHAT=/path/to/nanochat  identical prompts, tokens
                                                              and losses to nanochat on every task
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")  # Codespaces: uv run --locked --extra cpu pytest

from track3 import checkpoint, core_bundle  # noqa: E402
from track3.core_bundle import check_bundle, load_tasks  # noqa: E402
from track3.core_eval import (  # noqa: E402
    evaluate_core,
    evaluate_example,
    evaluate_task,
    forward_model,
    prepare_example,
    render_prompts_lm,
    render_prompts_mc,
    render_prompts_schema,
)
from track3.model import build_model, config_for_depth  # noqa: E402
from track3.optim import build_optimizer  # noqa: E402
from track3.tokenizer import Track3Tokenizer  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from core_fixtures import make_bundle  # noqa: E402
from trainer_fixtures import TOKENIZER_DIR, make_token_dir, tiny_config  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TOK = Track3Tokenizer.load(TOKENIZER_DIR)
V = TOK.vocab_size


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    b, manifest = make_bundle(tmp_path)
    monkeypatch.setattr(core_bundle, "MANIFEST", manifest)  # check the small bundle against its own record
    return b


class Oracle(torch.nn.Module):
    """Always predicts the next input token with certainty: every exact-match answer is right."""

    def forward(self, idx):
        logits = torch.full((*idx.shape, V), -30.0)
        logits.scatter_(-1, torch.roll(idx, -1, dims=1).unsqueeze(-1), 30.0)
        return logits


class Prefers(torch.nn.Module):
    """The same next-token distribution at every position, favouring one token."""

    def __init__(self, token_id: int):
        super().__init__()
        self.bias = torch.zeros(V)
        self.bias[token_id] = 10.0

    def forward(self, idx):
        return self.bias.expand(*idx.shape, V).clone()


def test_prompts_are_nanochats_templates():
    shots = [{"query": "Q1", "choices": ["a", "b"], "gold": 1}, {"query": "Q2", "choices": ["c", "d"], "gold": 0}]
    assert render_prompts_mc({"query": "Q3", "choices": [" x", " y"], "gold": 0}, "\nAnswer: ", shots) == [
        "Q1\nAnswer: b\n\nQ2\nAnswer: c\n\nQ3\nAnswer:  x", "Q1\nAnswer: b\n\nQ2\nAnswer: c\n\nQ3\nAnswer:  y"]
    item = {"context_options": ["A1", "A2"], "continuation": "end.", "gold": 0}
    assert render_prompts_schema(item, " ", None) == ["A1 end.", "A2 end."]
    lm_shot = [{"context": " C1  ", "continuation": "R1"}]
    assert render_prompts_lm({"context": "C2 ", "continuation": "R2"}, ": ", lm_shot) == ["C1: R1\n\nC2:", "C1: R1\n\nC2: R2"]


def test_scored_positions_cover_exactly_the_answer():
    data = [{"query": "Which?", "choices": [" cat", " big dog"], "gold": 0}]
    _, tokens, starts, ends = prepare_example(0, TOK, data, {"task_type": "multiple_choice", "num_fewshot": 0,
                                                               "continuation_delimiter": ""})
    assert [TOK.decode(t[s:e]) for t, s, e in zip(tokens, starts, ends)] == [" cat", " big dog"]
    assert all(t[0] == TOK.bos_id for t in tokens)
    data = [{"context_options": ["The cat because the cat", "The cat because the mat"], "continuation": "slept.", "gold": 0}]
    _, tokens, starts, ends = prepare_example(0, TOK, data, {"task_type": "schema", "num_fewshot": 0,
                                                               "continuation_delimiter": " "})
    assert {TOK.decode(t[s:e]) for t, s, e in zip(tokens, starts, ends)} == {" slept."}


def test_fewshot_examples_are_fixed_and_exclude_the_item(bundle):
    task = next(t for t in load_tasks(bundle) if t["label"] == "mc_task")
    a = prepare_example(3, TOK, task["data"], task["meta"])[0]
    b = prepare_example(3, TOK, task["data"], task["meta"])[0]
    assert a == b and a[0].count("Question 3:") == 1  # the item itself is never one of its examples


def test_exact_match_and_lowest_loss(bundle):
    tasks = {t["label"]: t for t in load_tasks(bundle)}
    lm, mc = tasks["lm_task"], tasks["mc_task"]
    assert evaluate_task(Oracle(), TOK, lm["data"], "cpu", lm["meta"]) == 1.0
    cat = TOK.encode(" cat")
    assert len(cat) == 1
    # A model that always expects " cat" picks it, so it is right exactly when the gold answer is " cat".
    assert evaluate_task(Prefers(cat[0]), TOK, mc["data"], "cpu", mc["meta"]) == pytest.approx(2 / 6)


def test_core_centres_and_averages(bundle):
    res = evaluate_core(Oracle(), TOK, load_tasks(bundle), "cpu", log=lambda *a: None)
    acc, cen = res["results"], res["centered"]
    assert acc["lm_task"] == 1.0 and cen["lm_task"] == 1.0
    assert cen["mc_task"] == pytest.approx((acc["mc_task"] - 0.25) / 0.75)
    assert cen["schema_task"] == pytest.approx((acc["schema_task"] - 0.5) / 0.5)
    assert res["core"] == pytest.approx(sum(cen.values()) / 3)


def test_max_per_task_takes_a_fixed_subset(bundle):
    tasks = load_tasks(bundle)
    seen = []

    def log(line):
        seen.append(line.split()[1])

    evaluate_core(Oracle(), TOK, tasks, "cpu", max_per_task=3, log=log)  # 3: the 2-shot task needs 2 others
    assert seen[:3] == ["3", "3", "3"]


def test_bundle_check_catches_changes(tmp_path):
    b, manifest = make_bundle(tmp_path)
    assert check_bundle(b, manifest) == []
    p = b / "eval_data" / "kinds" / "lm.jsonl"
    p.write_text(p.read_text().replace("Count", "count"))
    (b / "core.yaml").unlink()
    problems = check_bundle(b, manifest)
    assert any("lm.jsonl: differs" in x for x in problems) and any("core.yaml: missing" in x for x in problems)


def test_recorded_bundle_lists_the_22_tasks():
    files = json.loads(core_bundle.MANIFEST.read_text())["files"]
    assert "core.yaml" in files and "eval_meta_data.csv" in files
    assert len([f for f in files if f.startswith("eval_data/")]) == 21  # hellaswag serves two tasks


def _checkpoint(tmp_path) -> Path:
    model = build_model(config_for_depth(2, head_dim=64, sequence_len=256, compute_dtype="float32"), seed=0)
    with torch.no_grad():
        model.lm_head.weight.normal_(0, 0.05)  # not uniform, so the answers differ between examples
    return checkpoint.save(tmp_path / "ckpts", 7, model, build_optimizer(model, compile=False), {})


def _cli(ckpt, bundle, manifest, out, nproc):
    launcher = [sys.executable] if nproc == 1 else [sys.executable, "-m", "torch.distributed.run", "--standalone",
                                                     f"--nproc_per_node={nproc}"]
    cmd = [*launcher, "-m", "track3.core_eval", "--checkpoint", str(ckpt), "--bundle", str(bundle), "--tokenizer",
           str(TOKENIZER_DIR), "--manifest", str(manifest), "--out", str(out)]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600, cwd=ROOT)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    return json.loads(out.read_text())


def test_cli_on_a_checkpoint_two_processes_match_one(tmp_path):
    bundle, manifest = make_bundle(tmp_path)
    ckpt = _checkpoint(tmp_path)
    one = _cli(ckpt, bundle, manifest, tmp_path / "one.json", 1)
    two = _cli(ckpt, bundle, manifest, tmp_path / "two.json", 2)
    assert one["step"] == 7 and one["results"] == two["results"] and one["core"] == two["core"]


def test_trainer_reports_core(tmp_path, bundle):
    from track3.config import TrainConfig
    from track3.trainer import run

    make_token_dir(tmp_path / "tokens")
    s = run(TrainConfig.from_dict(tiny_config(tmp_path, num_iterations=10, eval_every=0, core_bundle=str(bundle),
                                              core_every=5, core_max_per_task=3)))
    assert s["core"] is not None and s["core_max_per_task"] == -1 and set(s["core_results"]) == {
        "mc_task", "schema_task", "lm_task"}
    lines = [json.loads(x) for x in (tmp_path / "run" / "metrics.jsonl").read_text().splitlines()]
    assert [(r["step"], r["core_max_per_task"]) for r in lines if "core" in r] == [(5, 3), (10, -1)]


def test_trainer_refuses_a_changed_bundle_before_training(tmp_path, bundle):
    from track3.config import TrainConfig
    from track3.trainer import run

    make_token_dir(tmp_path / "tokens")
    (bundle / "eval_meta_data.csv").write_text("changed")
    with pytest.raises(RuntimeError, match="eval bundle differs"):
        run(TrainConfig.from_dict(tiny_config(tmp_path, core_bundle=str(bundle))))
    assert not (tmp_path / "run" / "metrics.jsonl").exists()


REAL = os.environ.get("TRACK3_CORE_BUNDLE")


@pytest.mark.skipif(not REAL, reason="set TRACK3_CORE_BUNDLE to nanochat's eval_bundle directory")
def test_real_bundle_matches_the_record():
    assert check_bundle(REAL) == []
    tasks = load_tasks(REAL)
    assert len(tasks) == 22 and sum(len(t["data"]) for t in tasks) == 91037


@pytest.mark.skipif(not (REAL and os.environ.get("TRACK3_NANOCHAT")),
                    reason="set TRACK3_CORE_BUNDLE and TRACK3_NANOCHAT (a nanochat clone at 92d63d4)")
def test_same_prompts_tokens_and_losses_as_nanochat_on_every_task():
    sys.path.insert(0, os.environ["TRACK3_NANOCHAT"])
    from nanochat import core_eval as N

    class Adapter:  # nanochat's tokenizer interface over ours
        def get_bos_token_id(self):
            return TOK.bos_id

        def __call__(self, texts, prepend=None):
            return [[prepend, *TOK.encode(t)] for t in texts]

    from track3.core_eval import stack_sequences

    model = build_model(config_for_depth(2, head_dim=64, sequence_len=512, compute_dtype="float32"), seed=0)
    with torch.no_grad():
        model.lm_head.weight.normal_(0, 0.05)
    render = {"multiple_choice": (N.render_prompts_mc, N.batch_sequences_mc),
              "schema": (N.render_prompts_schema, N.batch_sequences_schema),
              "language_modeling": (N.render_prompts_lm, N.batch_sequences_lm)}
    for task in load_tasks(REAL):
        data = list(task["data"])
        random.Random(1337).shuffle(data)
        data = data[:50]  # the smallest task has 32 examples
        meta = task["meta"]
        for idx in range(5):
            prompts, tokens, starts, ends = prepare_example(idx, TOK, data, meta)
            rng = random.Random(1234 + idx)
            others = [i for i in range(len(data)) if i != idx]
            shots = [data[i] for i in rng.sample(others, meta["num_fewshot"])] if meta["num_fewshot"] else []
            r, b = render[meta["task_type"]]
            n_prompts = r(data[idx], meta["continuation_delimiter"], shots)
            assert prompts == n_prompts, task["label"]
            assert (tokens, starts, ends) == tuple(map(list, b(Adapter(), n_prompts))), task["label"]
            ids = stack_sequences(tokens, TOK.bos_id)
            ours, theirs = forward_model(model, ids), N.forward_model(model, ids)
            assert torch.equal(ours[1], theirs[1]) and torch.allclose(ours[0], theirs[0], equal_nan=True)
            assert N.evaluate_example(idx, model, Adapter(), data, "cpu", meta) == evaluate_example(
                idx, model, TOK, data, "cpu", meta)
