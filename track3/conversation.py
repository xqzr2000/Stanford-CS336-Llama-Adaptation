"""Conversations as tokens: how the chat model sees a dialogue, and which tokens it learns from.

A conversation is ``{"messages": [...]}``, alternating user and assistant, with an
optional system message first (merged into the first user message). An assistant
message is either a string or a list of parts: ``text``, ``python`` (a calculator
call the model writes) and ``python_output`` (the result, written by the engine at
inference time, not by the model).

Rendered, it is one row of token IDs:

    <|bos|> <|user_start|> ... <|user_end|> <|assistant_start|> ... <|assistant_end|> ...

and a **mask** of the same length: 1 where SFT trains the model to produce the
token (the assistant's text and calculator calls, and ``<|assistant_end|>``), 0
everywhere else (the user's words, ``<|bos|>``, the start tokens, and calculator
outputs, which come from Python). This is nanochat's ``render_conversation`` and
``render_for_completion`` (``nanochat/tokenizer.py``, MIT, commit 92d63d4); a test
compares them on real conversations.
"""

from __future__ import annotations

import copy


def render_conversation(tok, conversation: dict, max_tokens: int = 2048) -> tuple[list[int], list[int]]:
    """(ids, mask) for one conversation, cut to ``max_tokens``."""
    ids: list[int] = []
    mask: list[int] = []

    def add(token_ids, mask_val):
        if isinstance(token_ids, int):
            token_ids = [token_ids]
        ids.extend(token_ids)
        mask.extend([mask_val] * len(token_ids))

    if conversation["messages"][0]["role"] == "system":
        conversation = copy.deepcopy(conversation)
        messages = conversation["messages"]
        assert messages[1]["role"] == "user", "System message must be followed by a user message"
        messages[1]["content"] = messages[0]["content"] + "\n\n" + messages[1]["content"]
        messages = messages[1:]
    else:
        messages = conversation["messages"]
    assert len(messages) >= 1, f"Conversation has less than 1 message: {messages}"

    s = tok.special_ids
    user_start, user_end = s["<|user_start|>"], s["<|user_end|>"]
    assistant_start, assistant_end = s["<|assistant_start|>"], s["<|assistant_end|>"]
    python_start, python_end = s["<|python_start|>"], s["<|python_end|>"]
    output_start, output_end = s["<|output_start|>"], s["<|output_end|>"]

    add(tok.bos_id, 0)
    for i, message in enumerate(messages):
        must_be_from = "user" if i % 2 == 0 else "assistant"
        assert message["role"] == must_be_from, f"Message {i} is from {message['role']} but should be from {must_be_from}"
        content = message["content"]
        if message["role"] == "user":
            assert isinstance(content, str), "User messages are simply expected to be strings"
            add(user_start, 0)
            add(tok.encode(content), 0)
            add(user_end, 0)
        else:
            add(assistant_start, 0)
            if isinstance(content, str):
                add(tok.encode(content), 1)
            elif isinstance(content, list):
                for part in content:
                    value_ids = tok.encode(part["text"])
                    if part["type"] == "text":
                        add(value_ids, 1)
                    elif part["type"] == "python":
                        add(python_start, 1)
                        add(value_ids, 1)
                        add(python_end, 1)
                    elif part["type"] == "python_output":
                        # not supervised: at inference time Python writes these tokens
                        add(output_start, 0)
                        add(value_ids, 0)
                        add(output_end, 0)
                    else:
                        raise ValueError(f"Unknown part type: {part['type']}")
            else:
                raise ValueError(f"Unknown content type: {type(content)}")
            add(assistant_end, 1)
    return ids[:max_tokens], mask[:max_tokens]


def render_for_completion(tok, conversation: dict) -> list[int]:
    """The conversation without its last (assistant) message, ending in <|assistant_start|>."""
    conversation = copy.deepcopy(conversation)
    messages = conversation["messages"]
    assert messages[-1]["role"] == "assistant", "Last message must be from the Assistant"
    messages.pop()
    ids, _ = render_conversation(tok, conversation)
    ids.append(tok.special_ids["<|assistant_start|>"])
    return ids


def show_mask(tok, ids: list[int], mask: list[int]) -> str:
    """The rendered conversation as text, with trained-on tokens in [[double brackets]]."""
    out, run, trained = [], [], None
    for i, m in zip(ids, mask):
        if trained is not None and m != trained:
            text = tok.decode(run)
            out.append(f"[[{text}]]" if trained else text)
            run = []
        run.append(i)
        trained = m
    if run:
        text = tok.decode(run)
        out.append(f"[[{text}]]" if trained else text)
    return "".join(out)
