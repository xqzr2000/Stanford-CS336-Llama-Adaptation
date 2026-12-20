"""ChatCORE: how good the chat model is, computed as nanochat computes it.

Five tasks (track3/chat_tasks.py), each asked as a conversation:

* **categorical** (ARC-Easy, ARC-Challenge, MMLU): the question as a user message,
  then ``<|assistant_start|>``; the model's answer is whichever allowed letter it
  gives the highest logit at that position. Nothing is sampled.
* **generative** (GSM8K, HumanEval): the engine (track3/engine.py) writes an answer,
  greedily by default, with the calculator for GSM8K; GSM8K compares the number
  after ``####``, HumanEval runs the code against hidden tests (track3/execution.py).

Each accuracy is centered on chance (0.25 for the four-choice tasks, 0 for the
others) and **ChatCORE** is their mean; ``chatcore_cat`` is the mean over the three
categorical tasks alone. nanochat's ``scripts/chat_eval.py`` and the ChatCORE block
of ``scripts/chat_sft.py`` (MIT, commit 92d63d4); problems are split across
processes and the counts summed.

    python -m track3.chat_eval --checkpoint DIR --tokenizer DIR --data DIR [--tasks ARC-Easy,MMLU] [--max-problems N]
"""

from __future__ import annotations

import argparse
import time
from functools import partial

import torch

from track3 import distributed as D
from track3.atomic import write_json_atomic
from track3.chat_tasks import ARC, GSM8K, MMLU, HumanEval
from track3.conversation import render_for_completion
from track3.engine import Engine

ALL_TASKS = ["ARC-Easy", "ARC-Challenge", "MMLU", "GSM8K", "HumanEval"]
CATEGORICAL = {"ARC-Easy", "ARC-Challenge", "MMLU"}
BASELINES = {"ARC-Easy": 0.25, "ARC-Challenge": 0.25, "MMLU": 0.25, "GSM8K": 0.0, "HumanEval": 0.0}


def make_task(name: str, data_dir):
    return {
        "HumanEval": partial(HumanEval, data_dir),
        "MMLU": partial(MMLU, data_dir, subset="all", split="test"),
        "ARC-Easy": partial(ARC, data_dir, subset="ARC-Easy", split="test"),
        "ARC-Challenge": partial(ARC, data_dir, subset="ARC-Challenge", split="test"),
        "GSM8K": partial(GSM8K, data_dir, subset="main", split="test"),
    }[name]()


def _sum_across(num_passed: int, total: int, device) -> tuple[int, int]:
    if D.world_size() == 1:
        return num_passed, total
    t = torch.tensor([num_passed, total], dtype=torch.long, device=device)
    torch.distributed.all_reduce(t)
    return int(t[0].item()), int(t[1].item())


def run_generative_eval(task, tokenizer, model, engine, num_samples, max_new_tokens, temperature, top_k,
                        max_problems=None) -> float:
    rank, world = D.rank(), D.world_size()
    device = model.wte.weight.device
    n = len(task) if max_problems is None else min(len(task), max_problems)
    num_passed, total = 0, 0
    for i in range(rank, n, world):
        conversation = task[i]
        prompt = render_for_completion(tokenizer, conversation)
        results, _ = engine.generate_batch(prompt, num_samples=num_samples, max_tokens=max_new_tokens,
                                           temperature=temperature, top_k=top_k)
        completions = [tokenizer.decode(r[len(prompt):]) for r in results]
        num_passed += int(any(task.evaluate(conversation, c) for c in completions))
        total += 1
    num_passed, total = _sum_across(num_passed, total, device)
    return num_passed / total


@torch.no_grad()
def run_categorical_eval(task, tokenizer, model, batch_size, max_problems=None) -> float:
    rank, world = D.rank(), D.world_size()
    device = model.wte.weight.device
    bos = tokenizer.bos_id  # padding; those positions are never read
    n = len(task) if max_problems is None else min(len(task), max_problems)
    num_batches = -(-n // batch_size)
    letter_ids: dict[str, int] = {}
    num_passed, total = 0, 0
    for b in range(rank, num_batches, world):
        conversations = [task[i] for i in range(b * batch_size, min((b + 1) * batch_size, n))]
        prompts = [render_for_completion(tokenizer, c) for c in conversations]
        longest = max(len(p) for p in prompts)
        answer_pos = [len(p) - 1 for p in prompts]
        ids = torch.tensor([p + [bos] * (longest - len(p)) for p in prompts], dtype=torch.long, device=device)
        logits = model(ids)
        for j, conversation in enumerate(conversations):
            letters = conversation["letters"]
            for letter in letters:
                if letter not in letter_ids:
                    enc = tokenizer.encode(letter)
                    assert len(enc) == 1, "Each letter must be a single token"
                    letter_ids[letter] = enc[0]
            focus = logits[j, answer_pos[j], [letter_ids[x] for x in letters]]
            num_passed += int(task.evaluate(conversation, letters[focus.argmax(dim=-1).item()]))
            total += 1
    num_passed, total = _sum_across(num_passed, total, device)
    return num_passed / total


def run_chat_eval(task_name, model, tokenizer, engine, data_dir, batch_size=1, num_samples=1, max_new_tokens=512,
                  temperature=0.0, top_k=50, max_problems=None) -> float:
    task = make_task(task_name, data_dir)
    if task.eval_type == "generative":
        return run_generative_eval(task, tokenizer, model, engine, num_samples, max_new_tokens, temperature, top_k,
                                   max_problems=max_problems)
    if task.eval_type == "categorical":
        return run_categorical_eval(task, tokenizer, model, batch_size, max_problems=max_problems)
    raise ValueError(f"Unsupported task evaluation type: {task.eval_type}")


def centered_mean(results: dict, tasks) -> float:
    return sum((results[t] - BASELINES[t]) / (1.0 - BASELINES[t]) for t in tasks) / len(tasks)


def chatcore(model, tokenizer, data_dir, batch_size=8, max_cat=-1, max_sample=-1, tasks=ALL_TASKS,
             max_new_tokens=512, log=D.print0) -> dict:
    """ChatCORE over ``tasks``. ``max_cat`` / ``max_sample`` cap the problems per categorical /
    generative task (-1 = all; nanochat's SFT uses all and 24 during training)."""
    engine = Engine(model, tokenizer)
    results = {}
    for name in tasks:
        t0 = time.time()
        limit = max_cat if name in CATEGORICAL else max_sample
        results[name] = run_chat_eval(name, model, tokenizer, engine, data_dir, batch_size=batch_size,
                                      max_new_tokens=max_new_tokens, max_problems=None if limit < 0 else limit)
        log(f"{name:<14} {100 * results[name]:6.2f}%  ({time.time() - t0:.0f} s)")
    out = {"results": results}
    if set(tasks) == set(ALL_TASKS):
        out["chatcore"] = centered_mean(results, ALL_TASKS)
        out["chatcore_cat"] = centered_mean(results, sorted(CATEGORICAL))
        log(f"ChatCORE {out['chatcore']:.4f} | ChatCORE_cat {out['chatcore_cat']:.4f}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="ChatCORE on a Track 3 checkpoint")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--data", required=True, help="directory of the chat datasets (track3/chat_tasks.py)")
    parser.add_argument("--tasks", default=",".join(ALL_TASKS))
    parser.add_argument("--max-problems", type=int, default=-1, help="per task; -1 = all")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--attention-backend", default="sdpa")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    from track3.checkpoint import load_model
    from track3.tokenizer import Track3Tokenizer

    info = D.setup()
    from track3.checkpoint import resolve

    args.checkpoint = str(resolve(args.checkpoint))  # a run's checkpoints/ means its latest
    model, meta = load_model(args.checkpoint, device=info.device, attention_backend=args.attention_backend)
    tok = Track3Tokenizer.load(args.tokenizer)
    D.print0(f"ChatCORE on {args.checkpoint} (step {meta['step']}), {info.world_size} processes")
    out = chatcore(model, tok, args.data, batch_size=args.batch_size, max_cat=args.max_problems,
                   max_sample=args.max_problems, tasks=args.tasks.split(","), max_new_tokens=args.max_new_tokens)
    out["step"], out["checkpoint"] = meta["step"], str(args.checkpoint)
    if info.is_main and args.out:
        write_json_atomic(args.out, out)
    D.cleanup()


if __name__ == "__main__":
    main()
