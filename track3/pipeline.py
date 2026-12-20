"""Phase 1 as four steps: download, train the tokenizer, tokenize, write and verify the manifest.

Each step is a plain function of directories, so the same code runs on Modal
(track3/modal_data.py wraps each step in a Modal function and commits the
Volume afterwards), in the tests on a tiny synthetic dataset, and in the
walkthrough notebook on one real shard.

Every step can be re-run safely: files are written atomically, and a step skips
work whose output already exists and checks out.

Directory layout (on Modal, under /vol/climbmix):

    raw/shard_00000.parquet        downloaded shards, checked against Hugging Face's SHA-256
    raw/shard_00000.download.json  the download record
    tokenizer/tokenizer.json       the BPE part of the tokenizer
    tokenizer/tokenizer_meta.json  vocabulary size, special token IDs, checksum
    tokenizer/training.json        what the tokenizer was trained on
    tokens/shard_00000.bin         uint16 tokens
    tokens/shard_00000.json        that file's statistics
    tokens/manifest.json           every token file, with checksums; written only if verification passes
"""

from __future__ import annotations

import os
import time
from pathlib import Path

from track3 import climbmix
from track3.atomic import read_json, sha256_file, write_json_atomic
from track3.manifest import MANIFEST_FILE, build_manifest, verify
from track3.shards import tokenize_parquet
from track3.tokenizer import VOCAB_SIZE, Track3Tokenizer, check_tokenizer

FAILED_MANIFEST_FILE = "manifest.failed.json"


def _stem(index: int) -> str:
    return climbmix.shard_name(index).removesuffix(".parquet")


def download_step(indices: list[int], raw_dir: str | os.PathLike) -> list[dict]:
    """Download shards and record their checksums."""
    raw_dir = Path(raw_dir)
    records = []
    for i in indices:
        rec = climbmix.download_shard(i, raw_dir)
        write_json_atomic(raw_dir / f"{_stem(i)}.download.json", rec)
        print(f"{rec['shard']}: {'already there' if rec['skipped'] else 'downloaded'}, {rec['bytes'] / 1e6:.1f} MB")
        records.append(rec)
    return records


def tokenizer_step(
    raw_dir: str | os.PathLike,
    tokenizer_dir: str | os.PathLike,
    train_indices: list[int],
    max_chars: int,
    doc_cap: int = 10_000,
    vocab_size: int = VOCAB_SIZE,
    check_index: int = climbmix.VAL_SHARD,
) -> dict:
    """Train the tokenizer on training shards only, save it, and check it.

    ``check_index`` names a shard (the validation shard by default) whose first
    documents are used for the round-trip check; they are never trained on.
    """
    if check_index in train_indices:
        raise ValueError("the check shard must not be in the tokenizer's training text")
    raw_dir, tokenizer_dir = Path(raw_dir), Path(tokenizer_dir)
    paths = [raw_dir / climbmix.shard_name(i) for i in train_indices]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"download these shards first: {missing}")

    t0 = time.time()
    tok = Track3Tokenizer.train(climbmix.iter_capped_texts(paths, max_chars, doc_cap), vocab_size)
    seconds = time.time() - t0
    meta = tok.save(tokenizer_dir)

    samples = next(climbmix.iter_text_batches(raw_dir / climbmix.shard_name(check_index)))[:50]
    problems = check_tokenizer(tok, samples, vocab_size)
    record = {
        **meta,
        "trained_on": [p.name for p in paths],
        "max_chars": max_chars,
        "doc_cap": doc_cap,
        "train_seconds": round(seconds, 1),
        "check_problems": problems,
    }
    write_json_atomic(tokenizer_dir / "training.json", record)
    if problems:
        raise RuntimeError(f"tokenizer checks failed: {problems}")
    print(f"tokenizer: {vocab_size:,} entries, trained in {seconds:.0f} s, checks passed")
    return record


def tokenize_step(
    raw_dir: str | os.PathLike,
    tokenizer_dir: str | os.PathLike,
    tokens_dir: str | os.PathLike,
    index: int,
    max_documents: int | None = None,
) -> dict:
    """Tokenize one shard. Skips it if a matching token file already exists."""
    raw_dir, tokens_dir = Path(raw_dir), Path(tokens_dir)
    tok = Track3Tokenizer.load(tokenizer_dir)
    tok_sha = read_json(Path(tokenizer_dir) / "tokenizer_meta.json")["tokenizer_sha256"]
    stats_path = tokens_dir / f"{_stem(index)}.json"
    bin_path = tokens_dir / f"{_stem(index)}.bin"

    if stats_path.exists() and bin_path.exists():
        old = read_json(stats_path)
        if (
            old.get("tokenizer_sha256") == tok_sha
            and old.get("max_documents") == max_documents
            and bin_path.stat().st_size == old["tokens"] * 2
        ):
            return old

    t0 = time.time()
    stats = tokenize_parquet(raw_dir / climbmix.shard_name(index), tok, bin_path, max_documents)
    stats.update(tokenizer_sha256=tok_sha, max_documents=max_documents, seconds=round(time.time() - t0, 1))
    write_json_atomic(stats_path, stats)
    print(f"{bin_path.name}: {stats['tokens']:,} tokens from {stats['documents']:,} documents in {stats['seconds']} s")
    return stats


def manifest_step(
    raw_dir: str | os.PathLike,
    tokenizer_dir: str | os.PathLike,
    tokens_dir: str | os.PathLike,
    train_indices: list[int],
    val_index: int = climbmix.VAL_SHARD,
    hash_files: bool = True,
) -> tuple[dict, list[str]]:
    """Build the manifest from the per-shard statistics, then verify every file.

    The manifest is written as manifest.json only if verification passes;
    otherwise it goes to manifest.failed.json and the problems are returned.
    """
    raw_dir, tokens_dir = Path(raw_dir), Path(tokens_dir)
    if val_index in train_indices:
        raise ValueError("the validation shard is in the training list")
    tok_meta = read_json(Path(tokenizer_dir) / "tokenizer_meta.json")

    def stats(i: int) -> dict:
        s = dict(read_json(tokens_dir / f"{_stem(i)}.json"))
        if s.get("tokenizer_sha256") != tok_meta["tokenizer_sha256"]:
            raise ValueError(f"{_stem(i)} was tokenized with a different tokenizer")
        for key in ("tokenizer_sha256", "seconds"):
            s.pop(key, None)
        return s

    def source_sha(i: int) -> str:
        rec = raw_dir / f"{_stem(i)}.download.json"
        return read_json(rec)["sha256"] if rec.exists() else sha256_file(raw_dir / climbmix.shard_name(i))

    indices = [*train_indices, val_index]
    manifest = build_manifest(
        train=[stats(i) for i in train_indices],
        val=[stats(val_index)],
        tokenizer_meta=tok_meta,
        source_sha256={climbmix.shard_name(i): source_sha(i) for i in indices},
    )
    problems = verify(tokens_dir, manifest, hash_files=hash_files)
    if problems:
        write_json_atomic(tokens_dir / FAILED_MANIFEST_FILE, {"problems": problems, "manifest": manifest})
    else:
        write_json_atomic(tokens_dir / MANIFEST_FILE, manifest)
        (tokens_dir / FAILED_MANIFEST_FILE).unlink(missing_ok=True)
    return manifest, problems


def summarize(manifest: dict) -> str:
    """One readable paragraph about a manifest."""
    lines = []
    for split in ("train", "val"):
        t = manifest["splits"][split]["totals"]
        lines.append(
            f"{split}: {t['files']} files, {t['tokens']:,} tokens ({t['tokens'] * 2 / 1e9:.2f} GB), "
            f"{t['documents']:,} documents, {t['bytes_per_token']} bytes per token"
        )
    return "\n".join(lines)
