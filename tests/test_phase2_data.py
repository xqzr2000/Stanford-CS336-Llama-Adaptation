"""Phase 2 tests for the data loader (track3/data.py), on small synthetic token files."""

from __future__ import annotations

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")  # Codespaces: uv run --locked --extra cpu pytest

from track3.data import PackedLoader, TokenFiles  # noqa: E402

BOS = 511


def make_files(root, n_files=3, docs_per_file=200, max_len=120, seed=0):
    """Token files whose g-th document overall contains only the token g % 500, so rows can be traced back."""
    rng = np.random.default_rng(seed)
    paths, lengths, g = [], [], 0
    for f in range(n_files):
        docs = []
        for d in range(docs_per_file):
            n = int(rng.integers(1, max_len))
            docs.append(np.concatenate([[BOS], np.full(n, g % 500)]))
            g += 1
            lengths.append(n + 1)
        path = root / f"shard_{f:05d}.bin"
        np.concatenate(docs).astype(np.uint16).tofile(path)
        paths.append(path)
    return TokenFiles(paths, BOS), lengths


def nanochat_rows(docs, B, T, buffer_size, refill, n_batches):
    """nanochat's best-fit loop (dataloader.py, commit 92d63d4), transcribed over lists of token lists."""
    it, buf, out = iter(docs), [], []
    for _ in range(n_batches):
        for _ in range(B):
            row, cap = [], T + 1
            while len(row) < cap:
                while len(buf) < buffer_size:
                    buf.extend(next(it) for _ in range(refill))
                remaining = cap - len(row)
                best, best_len = -1, 0
                for i, d in enumerate(buf):
                    if best_len < len(d) <= remaining:
                        best, best_len = i, len(d)
                if best >= 0:
                    row += buf.pop(best)
                else:
                    shortest = min(range(len(buf)), key=lambda i: len(buf[i]))
                    row += buf.pop(shortest)[:remaining]
            out.append(row)
    return out


def test_packing_is_nanochats_rule(tmp_path):
    files, _ = make_files(tmp_path, max_len=150)
    docs = [np.asarray(files.tokens(f)[s : s + n]).tolist()
            for f in range(len(files)) for s, n in (files.document(f, d) for d in range(len(files.starts(f))))]
    B, T, n_batches = 4, 64, 20
    expected = nanochat_rows(docs, B, T, buffer_size=40, refill=8, n_batches=n_batches)
    loader = PackedLoader(files, B, T, buffer_size=40, refill=8)
    got = []
    for _ in range(n_batches):
        x, y = loader.next_batch()
        full = torch.cat([x, y[:, -1:]], dim=1)
        got += full.tolist()
    assert got == expected


def test_rows_start_at_documents_and_targets_shift(tmp_path):
    files, _ = make_files(tmp_path)
    x, y = PackedLoader(files, B=8, T=64).next_batch()
    assert x.shape == y.shape == (8, 64) and x.dtype == torch.int64
    assert torch.all(x[:, 0] == BOS)
    assert torch.equal(x[:, 1:], y[:, :-1])


def test_resume_gives_the_same_batches(tmp_path):
    files, _ = make_files(tmp_path)
    loader = PackedLoader(files, B=4, T=64, buffer_size=30, refill=8)
    for _ in range(7):
        loader.next_batch()
    state = json.loads(json.dumps(loader.state_dict()))  # it must survive JSON, as in a checkpoint
    expected = [loader.next_batch() for _ in range(10)]
    resumed = PackedLoader(files, B=4, T=64, buffer_size=30, refill=8, state=state)
    for (x1, y1), (x2, y2) in zip(expected, (resumed.next_batch() for _ in range(10))):
        assert torch.equal(x1, x2) and torch.equal(y1, y2)


def test_processes_see_disjoint_documents(tmp_path):
    files, _ = make_files(tmp_path, n_files=2, docs_per_file=101)
    seen = []
    for rank in range(2):
        loader = PackedLoader(files, B=2, T=48, rank=rank, world_size=2, buffer_size=10, refill=4)
        tokens = set()
        for _ in range(15):
            x, _ = loader.next_batch()
            tokens |= set(x.unique().tolist()) - {BOS}
        seen.append(tokens)
    assert seen[0] and seen[1] and not (seen[0] & seen[1])


def test_epochs_wrap_and_are_counted(tmp_path):
    files, _ = make_files(tmp_path, n_files=1, docs_per_file=30, max_len=40)
    loader = PackedLoader(files, B=2, T=32, buffer_size=5, refill=2)
    for _ in range(60):
        loader.next_batch()
    assert loader.epoch > 1


def test_long_documents_are_cropped_and_counted(tmp_path):
    files, _ = make_files(tmp_path, max_len=400)  # many documents longer than a row
    loader = PackedLoader(files, B=4, T=64, buffer_size=40, refill=8)
    for _ in range(30):
        loader.next_batch()
    assert 0.1 < loader.discarded_share < 0.9


def test_state_is_checked(tmp_path):
    files, _ = make_files(tmp_path)
    state = PackedLoader(files, B=2, T=32, rank=0, world_size=2).state_dict()
    with pytest.raises(ValueError, match="rank"):
        PackedLoader(files, B=2, T=32, rank=1, world_size=2, state=state)
    (tmp_path / "other").mkdir()
    other, _ = make_files(tmp_path / "other", n_files=2)
    with pytest.raises(ValueError, match="different list"):
        PackedLoader(other, B=2, T=32, rank=0, world_size=2, state=state)
