"""Generation for the chat model: a KV cache, several samples per prompt, and the calculator.

nanochat's ``nanochat/engine.py`` (MIT, commit 92d63d4), ported to our model. The
prompt is run once (prefill) into a batch-1 cache, which is then copied to one row
per sample; after that each step feeds one token per row. Each row ends at
``<|assistant_end|>`` or ``<|bos|>``.

**The calculator.** When a row writes ``<|python_start|> expression <|python_end|>``,
the engine evaluates the expression (arithmetic, or a string's ``.count(...)``, and
nothing else) and *forces* ``<|output_start|> result <|output_end|>`` into that row,
token by token, before the model continues. That is how GSM8K's worked answers
were rendered for SFT (track3/chat_tasks.py), so the model learns to call it.

Tokens forced by the engine have mask 0 in what ``generate`` yields; tokens the
model sampled have mask 1. A test checks that greedy generation here gives exactly
the tokens of the model's simple, cache-free ``generate``.
"""

from __future__ import annotations

import signal
import warnings
from collections import deque
from contextlib import contextmanager

import torch
import torch.nn.functional as F

from track3.attention import KVCache


# --- the calculator ---------------------------------------------------------------------------

@contextmanager
def timeout(duration, formula):
    def handler(signum, frame):
        raise Exception(f"'{formula}': timed out after {duration} seconds")

    signal.signal(signal.SIGALRM, handler)
    signal.alarm(duration)
    yield
    signal.alarm(0)


def eval_with_timeout(formula, max_time=3):
    try:
        with timeout(max_time, formula):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                return eval(formula, {"__builtins__": {}}, {})
    except Exception:
        signal.alarm(0)
        return None  # a wrong calculator call is the model's mistake, not an error


def use_calculator(expr):
    """Evaluate arithmetic (no **) or a string's .count(...); None for anything else."""
    expr = expr.replace(",", "")
    if all(x in "0123456789*+-/.() " for x in expr):
        if "**" in expr:
            return None
        return eval_with_timeout(expr)
    allowed = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'\"()._ "
    if not all(x in allowed for x in expr):
        return None
    dangerous = ["__", "import", "exec", "eval", "compile", "open", "file", "input", "raw_input", "globals",
                 "locals", "vars", "dir", "getattr", "setattr", "delattr", "hasattr"]
    if any(p in expr.lower() for p in dangerous):
        return None
    if ".count(" not in expr:
        return None
    return eval_with_timeout(expr)


# --- sampling ---------------------------------------------------------------------------------

@torch.inference_mode()
def sample_next_token(logits, rng, temperature=1.0, top_k=None):
    """One token per row of ``logits`` (B, V): greedy at temperature 0, else top-k sampling. Returns (B, 1)."""
    assert temperature >= 0.0, "temperature must be non-negative"
    if temperature == 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)
    if top_k is not None and top_k > 0:
        vals, idx = torch.topk(logits, min(top_k, logits.size(-1)), dim=-1)
        probs = F.softmax(vals / temperature, dim=-1)
        return idx.gather(1, torch.multinomial(probs, num_samples=1, generator=rng))
    probs = F.softmax(logits / temperature, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=rng)


class RowState:
    def __init__(self, current_tokens=None):
        self.current_tokens = current_tokens or []
        self.forced_tokens = deque()
        self.in_python_block = False
        self.python_expr_tokens = []
        self.completed = False


class Engine:
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer

    @torch.inference_mode()
    def generate(self, tokens, num_samples=1, max_tokens=None, temperature=1.0, top_k=None, seed=42):
        """Yield, per step, (next token of each row, 1 if sampled / 0 if forced)."""
        assert isinstance(tokens, list) and isinstance(tokens[0], int), "expecting list of ints"
        m = self.model.config
        device = self.model.wte.weight.device
        rng = torch.Generator(device=device)
        rng.manual_seed(seed)
        s = self.tokenizer.special_ids
        python_start, python_end = s["<|python_start|>"], s["<|python_end|>"]
        output_start, output_end = s["<|output_start|>"], s["<|output_end|>"]
        assistant_end, bos = s["<|assistant_end|>"], self.tokenizer.bos_id
        kv = {"num_heads": m.n_kv_head, "head_dim": m.head_dim, "num_layers": m.n_layer, "device": device, "dtype": m.dtype}

        prefill = KVCache(batch_size=1, seq_len=len(tokens), **kv)
        ids = torch.tensor([tokens], dtype=torch.long, device=device)
        logits = self.model(ids, kv_cache=prefill)[:, -1, :].expand(num_samples, -1)
        decode = KVCache(batch_size=num_samples,
                         seq_len=(len(tokens) + max_tokens) if max_tokens is not None else m.sequence_len, **kv)
        decode.prefill(prefill)
        del prefill

        rows = [RowState(tokens.copy()) for _ in range(num_samples)]
        num_generated = 0
        while True:
            if max_tokens is not None and num_generated >= max_tokens:
                break
            if all(r.completed for r in rows):
                break
            sampled = sample_next_token(logits, rng, temperature, top_k)[:, 0].tolist()
            column, masks = [], []
            for i, r in enumerate(rows):
                forced = len(r.forced_tokens) > 0
                masks.append(0 if forced else 1)
                nxt = r.forced_tokens.popleft() if forced else sampled[i]
                column.append(nxt)
                r.current_tokens.append(nxt)
                if nxt == assistant_end or nxt == bos:
                    r.completed = True
                if nxt == python_start:
                    r.in_python_block, r.python_expr_tokens = True, []
                elif nxt == python_end and r.in_python_block:
                    r.in_python_block = False
                    if r.python_expr_tokens:
                        result = use_calculator(self.tokenizer.decode(r.python_expr_tokens))
                        if result is not None:
                            r.forced_tokens.append(output_start)
                            r.forced_tokens.extend(self.tokenizer.encode(str(result)))
                            r.forced_tokens.append(output_end)
                    r.python_expr_tokens = []
                elif r.in_python_block:
                    r.python_expr_tokens.append(nxt)
            yield column, masks
            num_generated += 1
            ids = torch.tensor(column, dtype=torch.long, device=device).unsqueeze(1)
            logits = self.model(ids, kv_cache=decode)[:, -1, :]

    def generate_batch(self, tokens, num_samples=1, **kwargs):
        """Whole sequences (prompt included, end tokens not), and their masks."""
        s = self.tokenizer.special_ids
        assistant_end, bos = s["<|assistant_end|>"], self.tokenizer.bos_id
        results = [tokens.copy() for _ in range(num_samples)]
        masks = [[0] * len(tokens) for _ in range(num_samples)]
        completed = [False] * num_samples
        for column, column_masks in self.generate(tokens, num_samples, **kwargs):
            for i, (token, mask) in enumerate(zip(column, column_masks)):
                if not completed[i]:
                    if token == assistant_end or token == bos:
                        completed[i] = True
                    else:
                        results[i].append(token)
                        masks[i].append(mask)
            if all(completed):
                break
        return results, masks
