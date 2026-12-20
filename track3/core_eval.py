"""CORE: the score Track 3 is judged by, computed exactly as nanochat computes it.

CORE comes from the DCLM paper (https://arxiv.org/abs/2406.11794): 22 in-context
tasks (HellaSwag, ARC, PIQA, Winogrande, LAMBADA, SQuAD, ...). Each task's accuracy
is *centered* so that guessing scores 0 and a perfect score 1:

    centered = (accuracy - baseline) / (1 - baseline)

and CORE is the mean of the 22. GPT-2 XL scores 0.256525; that is Track 3's target.

Three kinds of task, all scored by the model's next-token losses, never by sampling:

* **multiple_choice**: the same question with each answer appended; the answer
  whose tokens have the lowest mean loss is the model's choice.
* **schema** (Winograd-style): different contexts followed by the same ending; the
  context under which the ending has the lowest mean loss is the choice.
* **language_modeling**: the answer counts only if every one of its tokens is the
  model's top prediction (greedy, exact match).

Few-shot examples are drawn with a fixed seed per example, so a score is
reproducible. Everything below the data loading is nanochat's ``nanochat/core_eval.py``
and ``scripts/base_eval.py`` (MIT licence, commit 92d63d4), kept line for line
where it decides a score; tests compare the two on the same model.

The tasks come in nanochat's eval bundle (track3/core_bundle.py downloads and checks it).

Run it on a checkpoint (one process, or several with torchrun):

    python -m track3.core_eval --checkpoint RUN/checkpoints/step_006612 --bundle DIR [--max-per-task 500]
"""

from __future__ import annotations

import argparse
import random
import time

import torch
from jinja2 import Template

from track3 import distributed as D
from track3.atomic import write_json_atomic
from track3.core_bundle import check_bundle, load_tasks  # noqa: F401  (load_tasks: used by callers)

GPT2_XL_CORE = 0.256525


# --- prompts (nanochat's templates, unchanged) -----------------------------------------------

def render_prompts_mc(item, continuation_delimiter, fewshot_examples=None):
    """Complete prompts for a multiple-choice question: one per answer."""
    template_str = """
{%- for example in fewshot_examples -%}
{{ example.query }}{{ continuation_delimiter }}{{ example.choices[example.gold] }}

{% endfor -%}
{{ item.query }}{{ continuation_delimiter }}{{ choice }}""".strip()
    template = Template(template_str)
    context = {"fewshot_examples": fewshot_examples or [], "continuation_delimiter": continuation_delimiter, "item": item}
    return [template.render(choice=choice, **context) for choice in item["choices"]]


def render_prompts_schema(item, continuation_delimiter, fewshot_examples=None):
    """Complete prompts for a schema question: one per context."""
    template_str = """
{%- for example in fewshot_examples -%}
{{ example.context_options[example.gold] }}{{ continuation_delimiter }}{{ example.continuation }}

{% endfor -%}
{{ context }}{{ continuation_delimiter }}{{ item.continuation }}""".strip()
    template = Template(template_str)
    context = {"fewshot_examples": fewshot_examples or [], "continuation_delimiter": continuation_delimiter, "item": item}
    return [template.render(context=option, **context) for option in item["context_options"]]


def render_prompts_lm(item, continuation_delimiter, fewshot_examples=None):
    """Two prompts for a language-modelling question: without and with the answer.

    The context is trimmed (some datasets have trailing whitespace), and so is the
    prompt without the answer, so that it is a clean prefix of the other in tokens.
    """
    template_str = """
{%- for example in fewshot_examples -%}
{{ example.context | trim }}{{ continuation_delimiter }}{{ example.continuation }}

{% endfor -%}
{{ item.context | trim }}{{ continuation_delimiter }}{% if include_continuation %}{{ item.continuation }}{% endif %}""".strip()
    template = Template(template_str)
    context = {"fewshot_examples": fewshot_examples or [], "continuation_delimiter": continuation_delimiter, "item": item}
    prompt_without = template.render(include_continuation=False, **context).strip()
    prompt_with = template.render(include_continuation=True, **context)
    return [prompt_without, prompt_with]


# --- token positions --------------------------------------------------------------------------

def find_common_length(token_sequences, direction="left"):
    """Length of the common prefix ('left') or suffix ('right') of the sequences."""
    min_len = min(len(seq) for seq in token_sequences)
    indices = {"left": range(min_len), "right": range(-1, -min_len - 1, -1)}[direction]
    for i, idx in enumerate(indices):
        token = token_sequences[0][idx]
        if not all(seq[idx] == token for seq in token_sequences):
            return i
    return min_len


def encode_all(tokenizer, prompts):
    """Each prompt as <|bos|> + its tokens (nanochat's ``tokenizer(prompts, prepend=bos)``)."""
    return [[tokenizer.bos_id, *ids] for ids in tokenizer.encode_batch(prompts)]


def batch_sequences_mc(tokenizer, prompts):
    tokens = encode_all(tokenizer, prompts)
    answer_start_idx = find_common_length(tokens, direction="left")
    return tokens, [answer_start_idx] * len(prompts), [len(x) for x in tokens]


def batch_sequences_schema(tokenizer, prompts):
    tokens = encode_all(tokenizer, prompts)
    suffix_length = find_common_length(tokens, direction="right")
    end_indices = [len(x) for x in tokens]
    return tokens, [ei - suffix_length for ei in end_indices], end_indices


def batch_sequences_lm(tokenizer, prompts):
    tokens_without, tokens_with = encode_all(tokenizer, prompts)
    start_idx, end_idx = len(tokens_without), len(tokens_with)
    assert start_idx < end_idx, "prompt without is supposed to be a prefix of prompt with"
    assert tokens_without == tokens_with[:start_idx], "prompt without is supposed to be a prefix of prompt with"
    return [tokens_with], [start_idx], [end_idx]


def stack_sequences(tokens, pad_token_id):
    """Pad on the right to the longest sequence."""
    input_ids = torch.full((len(tokens), max(len(x) for x in tokens)), pad_token_id, dtype=torch.long)
    for i, x in enumerate(tokens):
        input_ids[i, : len(x)] = torch.tensor(x, dtype=torch.long)
    return input_ids


# --- scoring ----------------------------------------------------------------------------------

@torch.no_grad()
def forward_model(model, input_ids):
    """Per-position losses (the last column NaN: it has no target) and argmax predictions."""
    batch_size, seq_len = input_ids.size()
    outputs = model(input_ids)
    target_ids = torch.roll(input_ids, shifts=-1, dims=1)
    losses = torch.nn.functional.cross_entropy(
        outputs.reshape(batch_size * seq_len, -1), target_ids.reshape(batch_size * seq_len), reduction="none"
    ).view(batch_size, seq_len)
    losses[:, -1] = float("nan")
    return losses, outputs.argmax(dim=-1)


def prepare_example(idx, tokenizer, data, task_meta):
    """The token sequences for one example, with where the scored part starts and ends."""
    item = data[idx]
    task_type = task_meta["task_type"]
    num_fewshot = task_meta["num_fewshot"]
    delimiter = task_meta["continuation_delimiter"]
    fewshot_examples = []
    if num_fewshot > 0:
        rng = random.Random(1234 + idx)
        available = [i for i in range(len(data)) if i != idx]
        fewshot_examples = [data[i] for i in rng.sample(available, num_fewshot)]
    if task_type == "multiple_choice":
        prompts = render_prompts_mc(item, delimiter, fewshot_examples)
        tokens, starts, ends = batch_sequences_mc(tokenizer, prompts)
    elif task_type == "schema":
        prompts = render_prompts_schema(item, delimiter, fewshot_examples)
        tokens, starts, ends = batch_sequences_schema(tokenizer, prompts)
    elif task_type == "language_modeling":
        prompts = render_prompts_lm(item, delimiter, fewshot_examples)
        tokens, starts, ends = batch_sequences_lm(tokenizer, prompts)
    else:
        raise ValueError(f"Unsupported task type: {task_type}")
    return prompts, tokens, starts, ends


@torch.no_grad()
def evaluate_example(idx, model, tokenizer, data, device, task_meta):
    """True if the model gets example ``idx`` right."""
    _, tokens, start_idxs, end_idxs = prepare_example(idx, tokenizer, data, task_meta)
    input_ids = stack_sequences(tokens, tokenizer.bos_id).to(device)  # <|bos|> as padding is fine
    losses, predictions = forward_model(model, input_ids)
    task_type = task_meta["task_type"]
    if task_type == "language_modeling":
        si, ei = start_idxs[0], end_idxs[0]
        return torch.all(predictions[0, si - 1 : ei - 1] == input_ids[0, si:ei]).item()
    mean_losses = [losses[i, si - 1 : ei - 1].mean().item() for i, (si, ei) in enumerate(zip(start_idxs, end_idxs))]
    return mean_losses.index(min(mean_losses)) == data[idx]["gold"]


def evaluate_task(model, tokenizer, data, device, task_meta):
    """Accuracy on one task, with the examples split across processes."""
    rank, world = D.rank(), D.world_size()
    correct = torch.zeros(len(data), dtype=torch.float32, device=device)
    for idx in range(rank, len(data), world):
        correct[idx] = float(evaluate_example(idx, model, tokenizer, data, device, task_meta))
    if world > 1:
        torch.distributed.barrier()
        torch.distributed.all_reduce(correct, op=torch.distributed.ReduceOp.SUM)
    return correct.mean().item()


def evaluate_core(model, tokenizer, tasks: list[dict], device, max_per_task: int = -1, log=D.print0) -> dict:
    """CORE over ``tasks`` (from ``load_tasks``). ``max_per_task`` > 0 uses a fixed random subset."""
    results, centered = {}, {}
    for task in tasks:
        t0 = time.time()
        data = list(task["data"])
        random.Random(1337).shuffle(data)  # the same subset every time
        if max_per_task > 0:
            data = data[:max_per_task]
        accuracy = evaluate_task(model, tokenizer, data, device, task["meta"])
        baseline = 0.01 * task["baseline"]
        results[task["label"]] = accuracy
        centered[task["label"]] = (accuracy - baseline) / (1.0 - baseline)
        log(f"{task['label']:<34} {len(data):>6} examples | accuracy {accuracy:.4f} | centered {centered[task['label']]:+.4f} | {time.time() - t0:.1f} s")
    core = sum(centered.values()) / len(centered)
    log(f"CORE {core:.4f} (GPT-2 XL: {GPT2_XL_CORE})")
    return {"core": core, "results": results, "centered": centered, "max_per_task": max_per_task}


def main() -> None:
    parser = argparse.ArgumentParser(description="CORE on a Track 3 checkpoint")
    parser.add_argument("--checkpoint", required=True, help="a step_* directory")
    parser.add_argument("--bundle", required=True, help="the eval_bundle directory")
    parser.add_argument("--tokenizer", required=True, help="the tokenizer directory")
    parser.add_argument("--max-per-task", type=int, default=-1)
    parser.add_argument("--attention-backend", default="sdpa")
    parser.add_argument("--out", default="", help="write the results here as JSON")
    parser.add_argument("--manifest", default=None, help="file record to check the bundle against (tests only)")
    args = parser.parse_args()

    from track3.checkpoint import load_model
    from track3.tokenizer import Track3Tokenizer

    info = D.setup()
    problems = check_bundle(args.bundle, args.manifest)
    if problems:
        raise RuntimeError("eval bundle differs from the recorded one:\n" + "\n".join(problems))
    from track3.checkpoint import resolve

    args.checkpoint = str(resolve(args.checkpoint))  # a run's checkpoints/ means its latest
    model, meta = load_model(args.checkpoint, device=info.device, attention_backend=args.attention_backend)
    tok = Track3Tokenizer.load(args.tokenizer)
    D.print0(f"CORE on {args.checkpoint} (step {meta['step']}), {info.world_size} processes")
    out = evaluate_core(model, tok, load_tasks(args.bundle), info.device, args.max_per_task)
    out["step"], out["checkpoint"] = meta["step"], str(args.checkpoint)
    if info.is_main and args.out:
        write_json_atomic(args.out, out)
    D.cleanup()


if __name__ == "__main__":
    main()
