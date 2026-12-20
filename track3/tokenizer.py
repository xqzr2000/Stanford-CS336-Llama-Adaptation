"""Track 3's tokenizer: a 32,768-entry byte-level BPE with nanochat's special tokens.

Layout of the 32,768 IDs, the same as nanochat's:

    0 .. 32,758      the BPE vocabulary: 256 byte tokens, then 32,503 merges
    32,759 .. 32,767 the nine special tokens, in SPECIAL_TOKENS order

Every document starts with <|bos|>. The other eight special tokens are used only
in Phase 6, to turn conversations into token IDs, but they are reserved now so
the embedding table never has to be resized.

Ordinary text never turns into a special token. A web page that happens to
contain the characters "<|assistant_start|>" is encoded as plain text, the way
nanochat's ``encode_ordinary`` does it. That is why the special tokens are not
registered with the Hugging Face tokenizer: if they were, it would match them
inside raw text. Special token IDs are only ever inserted by our own code.

The pre-tokenizer splits text with nanochat's regular expression before BPE
merges are learned or applied, so a token never spans, say, a word and the
space before the next word. It is GPT-4's pattern, except that digits are
grouped one or two at a time instead of up to three: nanochat found that wastes
fewer of a 32K vocabulary's entries on numbers.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence
from pathlib import Path

from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

from track3.atomic import read_json, sha256_file, write_bytes_atomic, write_json_atomic

VOCAB_SIZE = 32_768

SPECIAL_TOKENS = [
    "<|bos|>",  # starts every document
    "<|user_start|>",  # Phase 6: user messages
    "<|user_end|>",
    "<|assistant_start|>",  # Phase 6: assistant messages
    "<|assistant_end|>",
    "<|python_start|>",  # Phase 6: the assistant calls a Python tool
    "<|python_end|>",
    "<|output_start|>",  # Phase 6: the tool's output, returned to the assistant
    "<|output_end|>",
]
BOS = SPECIAL_TOKENS[0]

# nanochat's split pattern (GPT-4's, with \p{N}{1,2} for numbers).
SPLIT_PATTERN = (
    r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,2}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
)

TOKENIZER_FILE = "tokenizer.json"
META_FILE = "tokenizer_meta.json"


def _empty_bpe() -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(SPLIT_PATTERN), behavior="isolated"),
            # Map each byte to a printable character, so BPE works on bytes and
            # any UTF-8 text (or broken UTF-8) can be encoded.
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    return tok


class Track3Tokenizer:
    """The BPE vocabulary plus the nine special tokens at the top of the ID range."""

    def __init__(self, bpe: Tokenizer, vocab_size: int = VOCAB_SIZE):
        n_bpe = bpe.get_vocab_size(with_added_tokens=True)
        if n_bpe != vocab_size - len(SPECIAL_TOKENS):
            raise ValueError(f"BPE part has {n_bpe} entries, expected {vocab_size - len(SPECIAL_TOKENS)}")
        if bpe.get_added_tokens_decoder():
            raise ValueError("the BPE tokenizer must not have added tokens (they would match inside raw text)")
        self.bpe = bpe
        self.vocab_size = vocab_size
        self.special_ids = {name: n_bpe + i for i, name in enumerate(SPECIAL_TOKENS)}
        self.special_names = {i: name for name, i in self.special_ids.items()}
        self.bos_id = self.special_ids[BOS]

    # --- training -----------------------------------------------------------------

    @classmethod
    def train(cls, texts: Iterable[str], vocab_size: int = VOCAB_SIZE, show_progress: bool = False):
        """Learn BPE merges from ``texts`` until the vocabulary is full."""
        bpe = _empty_bpe()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size - len(SPECIAL_TOKENS),
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),  # all 256 bytes, always
            special_tokens=[],
            show_progress=show_progress,
        )
        bpe.train_from_iterator(texts, trainer)
        got = bpe.get_vocab_size()
        if got != vocab_size - len(SPECIAL_TOKENS):
            raise ValueError(
                f"training text only supported {got} BPE entries; "
                f"{vocab_size - len(SPECIAL_TOKENS)} needed for vocab_size={vocab_size}. Use more text."
            )
        return cls(bpe, vocab_size)

    # --- encoding and decoding -------------------------------------------------------

    def encode(self, text: str) -> list[int]:
        """Ordinary text to IDs. Never produces a special token."""
        return self.bpe.encode(text, add_special_tokens=False).ids

    def encode_batch(self, texts: Sequence[str]) -> list[list[int]]:
        """Many texts at once; the Rust library spreads them over the CPU cores."""
        return [e.ids for e in self.bpe.encode_batch(list(texts), add_special_tokens=False)]

    def encode_document(self, text: str) -> list[int]:
        """A pretraining document: <|bos|> followed by the text."""
        return [self.bos_id, *self.encode(text)]

    def decode(self, ids: Sequence[int]) -> str:
        """IDs to text, with special tokens written out by name."""
        out: list[str] = []
        run: list[int] = []
        for i in ids:
            i = int(i)
            if i in self.special_names:
                if run:
                    out.append(self.bpe.decode(run, skip_special_tokens=False))
                    run = []
                out.append(self.special_names[i])
            elif 0 <= i < self.vocab_size:
                run.append(i)
            else:
                raise ValueError(f"token ID {i} outside 0..{self.vocab_size - 1}")
        if run:
            out.append(self.bpe.decode(run, skip_special_tokens=False))
        return "".join(out)

    def token_byte_lengths(self) -> list[int]:
        """How many bytes of text each token ID stands for; 0 for the special tokens.

        Used by bits per byte (track3/evaluate.py), which divides the loss by the
        bytes of text predicted, so models with different tokenizers compare fairly.
        Counted from the byte-level alphabet, so tokens that are part of a UTF-8
        character count correctly.
        """
        char_to_byte = {c: b for b, c in enumerate(_byte_level_chars())}
        lengths = [0] * self.vocab_size
        for token, i in self.bpe.get_vocab().items():
            lengths[i] = len(token) if all(ch in char_to_byte for ch in token) else len(token.encode())
        return lengths

    def token_str(self, i: int) -> str:
        """How one token looks, for inspection: special name, or its text."""
        return self.special_names.get(i) or self.bpe.decode([i])

    # --- saving and loading ---------------------------------------------------------

    def save(self, directory: str | os.PathLike) -> dict:
        directory = Path(directory)
        tok_path = directory / TOKENIZER_FILE
        write_bytes_atomic(tok_path, self.bpe.to_str(pretty=True).encode())
        meta = {
            "vocab_size": self.vocab_size,
            "bpe_entries": self.vocab_size - len(SPECIAL_TOKENS),
            "special_tokens": self.special_ids,
            "split_pattern": SPLIT_PATTERN,
            "tokenizer_sha256": sha256_file(tok_path),
        }
        write_json_atomic(directory / META_FILE, meta)
        return meta

    @classmethod
    def load(cls, directory: str | os.PathLike):
        directory = Path(directory)
        meta = read_json(directory / META_FILE)
        tok_path = directory / TOKENIZER_FILE
        if sha256_file(tok_path) != meta["tokenizer_sha256"]:
            raise ValueError(f"{tok_path} does not match the checksum in {META_FILE}")
        tok = cls(Tokenizer.from_file(str(tok_path)), meta["vocab_size"])
        if tok.special_ids != meta["special_tokens"]:
            raise ValueError("special token IDs differ from the saved metadata")
        return tok


def _byte_level_chars() -> list[str]:
    """The 256 printable characters byte-level BPE uses for bytes 0-255 (GPT-2's table)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    table = dict(zip(bs, cs))
    return [chr(table[b]) for b in range(256)]


def check_tokenizer(tok: Track3Tokenizer, samples: Sequence[str] = (), vocab_size: int = VOCAB_SIZE) -> list[str]:
    """The Phase 1 tokenizer checks. Returns a list of problems; empty means it passed.

    ``vocab_size`` is 32,768 for the real tokenizer; the notebook's small demo
    tokenizer passes its own size.
    """
    problems = []
    if tok.vocab_size != vocab_size:
        problems.append(f"vocab size {tok.vocab_size}, expected {vocab_size}")
    expected = {name: vocab_size - len(SPECIAL_TOKENS) + i for i, name in enumerate(SPECIAL_TOKENS)}
    if tok.special_ids != expected:
        problems.append(f"special token IDs {tok.special_ids}, expected {expected}")
    if tok.vocab_size > 2**16:
        problems.append("IDs don't fit in uint16")
    literal = "".join(SPECIAL_TOKENS)
    if set(tok.encode(literal)) & set(tok.special_ids.values()):
        problems.append("special token text inside a document encoded as a special token")
    for text in [*samples, "Hello, world! 12345 café 🚀 \n\n  x", literal]:
        if tok.decode(tok.encode(text)) != text:
            problems.append(f"round trip failed for {text[:40]!r}")
    return problems
