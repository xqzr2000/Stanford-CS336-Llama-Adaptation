"""Tokenize one parquet shard of text into one file of token IDs.

The output is the simplest format a training loop can read: every document's
tokens, each document starting with <|bos|>, concatenated into one flat array of
unsigned 16-bit integers (``uint16``) and written as raw bytes. A 32,768-entry
vocabulary fits in 16 bits, so each token costs two bytes on disk.

The trainer can then ``numpy.memmap`` the file and slice training windows out of
it without parsing anything. Document boundaries stay visible through the
<|bos|> tokens.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np

from track3.atomic import atomic_path
from track3.climbmix import iter_text_batches
from track3.tokenizer import Track3Tokenizer

TOKEN_DTYPE = np.uint16


def tokenize_parquet(
    parquet_path: str | os.PathLike,
    tok: Track3Tokenizer,
    out_path: str | os.PathLike,
    max_documents: int | None = None,
) -> dict:
    """Write ``out_path`` (a .bin file of uint16 tokens) and return its statistics.

    ``max_documents`` stops early; the notebook uses it to tokenize a slice.
    The statistics become this file's entry in the manifest.
    """
    if tok.vocab_size > np.iinfo(TOKEN_DTYPE).max + 1:
        raise ValueError(f"vocab size {tok.vocab_size} doesn't fit in {TOKEN_DTYPE.__name__}")
    out_path = Path(out_path)
    h = hashlib.sha256()
    documents = tokens = text_bytes = 0
    max_id = 0
    with atomic_path(out_path) as tmp, open(tmp, "wb") as f:
        for batch in iter_text_batches(parquet_path):
            if max_documents is not None:
                batch = batch[: max_documents - documents]
                if not batch:
                    break
            for ids in tok.encode_batch(batch):
                arr = np.empty(len(ids) + 1, dtype=TOKEN_DTYPE)
                arr[0] = tok.bos_id
                arr[1:] = ids
                data = arr.tobytes()
                f.write(data)
                h.update(data)
                tokens += len(arr)
                if ids:
                    max_id = max(max_id, max(ids))
            documents += len(batch)
            text_bytes += sum(len(t.encode("utf-8")) for t in batch)
            if max_documents is not None and documents >= max_documents:
                break
    max_id = max(max_id, tok.bos_id)
    return {
        "file": out_path.name,
        "source": Path(parquet_path).name,
        "sha256": h.hexdigest(),
        "documents": documents,
        "tokens": tokens,  # including one <|bos|> per document
        "text_bytes": text_bytes,  # UTF-8 bytes of the documents' text
        "max_token_id": max_id,
    }


def load_tokens(path: str | os.PathLike) -> np.ndarray:
    """Map a token file into memory without reading it all."""
    return np.memmap(path, dtype=TOKEN_DTYPE, mode="r")


def bytes_per_token(text_bytes: int, tokens: int, documents: int) -> float:
    """Average UTF-8 bytes of text per token, not counting the <|bos|> tokens.

    Higher means the tokenizer packs more text into each token, so the same
    number of training tokens covers more text.
    """
    return text_bytes / (tokens - documents)
