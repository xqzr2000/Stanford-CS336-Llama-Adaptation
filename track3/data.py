"""The training data loader: Phase 1's token files packed into rows, nanochat's way.

**Rows.** Every row of a batch is T + 1 tokens (inputs, plus the next token as the
target) and starts at a document's <|bos|>, so every token can see its document's
beginning. Documents are packed with nanochat's best-fit rule (its
``nanochat/dataloader.py``): from a buffer of about 1,000 documents, put in the
longest one that still fits; when none fits, fill the rest of the row with the
start of the shortest one and throw the remainder away. There is no padding.

**What that costs.** A document longer than a row never fits, and is only ever
used when it is the shortest left, so long documents pile up in the buffer and,
once it is full of them, every row ends with a cropped one. On ClimbMix at 2,048
tokens this settles at about 23% of tokens discarded (measured December 19,
2026; nanochat quotes about 35% on FineWeb-Edu). We keep the rule anyway:
nanochat's results, which the budget relies on, were measured with it.

**Processes.** Each process takes every ``world_size``-th document of every file,
so the processes see disjoint data.

**Resuming exactly.** The loader's state is where it is in the files plus the
buffer's contents (as references, not tokens). Saved in a checkpoint, it makes a
resumed run see exactly the batches an uninterrupted one would. (nanochat's
loader skips ahead slightly on resume and refills its buffer.)

**Epochs.** At the end of the files the loader starts again, and ``epoch`` counts
up, so a run that outgrows the data is visible in its logs.
"""

from __future__ import annotations

import bisect
import math
import os
from pathlib import Path

import numpy as np
import torch

from track3.atomic import read_json
from track3.shards import load_tokens

BUFFER_SIZE = 1000  # documents kept to choose from (nanochat's buffer_size)
REFILL = 128  # documents added at a time when the buffer runs low (nanochat's tokenizer batch)


class TokenFiles:
    """A split's token files, with each file's document starts found on first use."""

    def __init__(self, paths: list[str | os.PathLike], bos_id: int):
        if not paths:
            raise ValueError("no token files")
        self.paths = [Path(p) for p in paths]
        self.bos_id = bos_id
        self._tokens: dict[int, np.ndarray] = {}
        self._starts: dict[int, np.ndarray] = {}

    @classmethod
    def from_manifest(cls, tokens_dir: str | os.PathLike, split: str, manifest: dict | None = None):
        tokens_dir = Path(tokens_dir)
        manifest = manifest or read_json(tokens_dir / "manifest.json")
        files = [tokens_dir / r["file"] for r in manifest["splits"][split]["files"]]
        return cls(files, manifest["tokenizer"]["special_tokens"]["<|bos|>"])

    def __len__(self) -> int:
        return len(self.paths)

    def tokens(self, f: int) -> np.ndarray:
        if f not in self._tokens:
            self._tokens[f] = load_tokens(self.paths[f])
        return self._tokens[f]

    def starts(self, f: int) -> np.ndarray:
        """Positions of every <|bos|> in file f: where its documents start."""
        if f not in self._starts:
            arr = np.asarray(self.tokens(f))
            starts = np.flatnonzero(arr == self.bos_id)
            if len(starts) == 0 or starts[0] != 0:
                raise ValueError(f"{self.paths[f].name} doesn't start with <|bos|>")
            self._starts[f] = starts
        return self._starts[f]

    def document(self, f: int, d: int) -> tuple[int, int]:
        """(start, length) of document d of file f."""
        starts = self.starts(f)
        end = starts[d + 1] if d + 1 < len(starts) else len(self.tokens(f))
        return int(starts[d]), int(end - starts[d])


class PackedLoader:
    """Batches of (inputs, targets), each (B, T), for one process.

    ``state_dict()`` / ``state`` let a run resume with exactly the same batches.
    """

    def __init__(self, files: TokenFiles, B: int, T: int, rank: int = 0, world_size: int = 1,
                 device: str | torch.device = "cpu", state: dict | None = None,
                 buffer_size: int = BUFFER_SIZE, refill: int = REFILL):
        self.files, self.B, self.T = files, B, T
        self.rank, self.world = rank, world_size
        self.device = torch.device(device)
        self.buffer_size, self.refill = buffer_size, refill
        # The buffer is kept sorted by (length, arrival), so "longest that fits" and
        # "shortest" are binary searches. refs[i] = (file, start) for keys[i].
        self.keys: list[tuple[int, int]] = []
        self.refs: list[tuple[int, int]] = []
        self.epoch, self.file, self.doc, self.arrivals = 1, 0, rank, 0
        self.tokens_taken = 0  # tokens of documents removed from the buffer (used or cropped away)
        self.tokens_used = 0  # tokens placed in rows
        if state is not None:
            self.load_state_dict(state)

    # --- the document stream ---------------------------------------------------------------------

    def _next_document(self) -> tuple[int, int, int]:
        """(file, start, length) of this process's next document, wrapping into a new epoch."""
        while True:
            n_docs = len(self.files.starts(self.file))
            if self.doc < n_docs:
                start, length = self.files.document(self.file, self.doc)
                f = self.file
                self.doc += self.world
                return f, start, length
            self.doc -= n_docs  # keep each process's stride across file boundaries
            self.file += 1
            if self.file == len(self.files):
                self.file, self.epoch = 0, self.epoch + 1

    def _top_up(self) -> None:
        while len(self.keys) < self.buffer_size:
            for _ in range(self.refill):
                f, start, length = self._next_document()
                key = (length, self.arrivals)
                self.arrivals += 1
                i = bisect.bisect_left(self.keys, key)
                self.keys.insert(i, key)
                self.refs.insert(i, (f, start))

    def _take(self, i: int) -> tuple[int, int, int]:
        (length, _), (f, start) = self.keys.pop(i), self.refs.pop(i)
        self.tokens_taken += length
        return f, start, length

    # --- packing ---------------------------------------------------------------------------------

    def _fill_row(self, row: np.ndarray) -> None:
        cap, pos = len(row), 0
        while pos < cap:
            self._top_up()
            remaining = cap - pos
            i = bisect.bisect_right(self.keys, (remaining, math.inf))  # first document longer than the space
            if i > 0:  # the longest that fits; the earliest-arrived among equally long ones
                longest = self.keys[i - 1][0]
                f, start, length = self._take(bisect.bisect_left(self.keys, (longest, -1)))
                row[pos : pos + length] = self.files.tokens(f)[start : start + length]
                pos += length
            else:  # nothing fits: crop the shortest to fill the row exactly
                f, start, _ = self._take(0)
                row[pos:] = self.files.tokens(f)[start : start + remaining]
                pos = cap
        self.tokens_used += cap

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        rows = np.empty((self.B, self.T + 1), dtype=np.int64)
        for r in range(self.B):
            self._fill_row(rows[r])
        t = torch.from_numpy(rows)
        if self.device.type == "cuda":
            t = t.pin_memory().to(self.device, non_blocking=True)
        return t[:, :-1], t[:, 1:]

    def __iter__(self):
        while True:
            yield self.next_batch()

    @property
    def discarded_share(self) -> float:
        """Share of the tokens taken from documents so far that were cropped away."""
        return 1 - self.tokens_used / self.tokens_taken if self.tokens_taken else 0.0

    # --- resuming --------------------------------------------------------------------------------

    def state_dict(self) -> dict:
        return {
            "rank": self.rank, "world_size": self.world, "B": self.B, "T": self.T,
            "epoch": self.epoch, "file": self.file, "doc": self.doc, "arrivals": self.arrivals,
            "tokens_taken": self.tokens_taken, "tokens_used": self.tokens_used,
            "buffer": [[length, arrival, f, start] for (length, arrival), (f, start) in zip(self.keys, self.refs)],
            "files": [p.name for p in self.files.paths],
        }

    def load_state_dict(self, state: dict) -> None:
        if (state["rank"], state["world_size"]) != (self.rank, self.world):
            raise ValueError(f"loader state is for rank {state['rank']} of {state['world_size']}, not {self.rank} of {self.world}")
        if state["files"] != [p.name for p in self.files.paths]:
            raise ValueError("loader state was saved for a different list of token files")
        self.epoch, self.file, self.doc, self.arrivals = state["epoch"], state["file"], state["doc"], state["arrivals"]
        self.tokens_taken, self.tokens_used = state["tokens_taken"], state["tokens_used"]
        self.keys = [(length, arrival) for length, arrival, _, _ in state["buffer"]]
        self.refs = [(f, start) for _, _, f, start in state["buffer"]]
