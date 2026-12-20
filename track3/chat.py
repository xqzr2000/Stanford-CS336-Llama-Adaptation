"""Talk to the chat model: a conversation kept turn by turn, answered by the engine.

    from track3.chat import Chat
    chat = Chat(model, tokenizer)
    print(chat.ask("Why is the sky blue?"))
    print(chat.ask("And at sunset?"))   # the earlier turns are part of the prompt

or, in a terminal, ``python -m track3.chat --model EXPORT_DIR`` (from track3/export.py).
Answers are sampled (temperature 0.6, top-k 50 by default, as nanochat's chat CLI);
the calculator works as in GSM8K.
"""

from __future__ import annotations

import argparse

from track3.conversation import render_for_completion
from track3.engine import Engine


class Chat:
    def __init__(self, model, tokenizer, system: str | None = None):
        self.engine, self.tok = Engine(model, tokenizer), tokenizer
        self.messages: list[dict] = [{"role": "system", "content": system}] if system else []

    def prompt_tokens(self) -> list[int]:
        return render_for_completion(self.tok, {"messages": [*self.messages, {"role": "assistant", "content": ""}]})

    def ask(self, text: str, temperature: float = 0.6, top_k: int = 50, max_tokens: int = 256, seed: int = 42) -> str:
        self.messages.append({"role": "user", "content": text})
        prompt = self.prompt_tokens()
        (tokens,), _ = self.engine.generate_batch(prompt, max_tokens=max_tokens, temperature=temperature, top_k=top_k,
                                                  seed=seed)
        answer = self.tok.decode(tokens[len(prompt):])
        self.messages.append({"role": "assistant", "content": answer})
        return answer

    def reset(self) -> None:
        self.messages = [m for m in self.messages if m["role"] == "system"]


def main() -> None:
    import torch

    from track3.export import load_exported

    parser = argparse.ArgumentParser(description="Chat with an exported Track 3 model")
    parser.add_argument("--model", required=True)
    parser.add_argument("--temperature", type=float, default=0.6)
    args = parser.parse_args()
    model, tok = load_exported(args.model, device="cuda" if torch.cuda.is_available() else "cpu")
    chat = Chat(model, tok)
    print("Type a message; 'reset' starts over, 'quit' ends.")
    while True:
        text = input("you> ").strip()
        if text == "quit":
            break
        if text == "reset":
            chat.reset()
            continue
        print("model>", chat.ask(text, temperature=args.temperature))


if __name__ == "__main__":
    main()
