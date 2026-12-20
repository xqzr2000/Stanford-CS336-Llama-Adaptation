"""The manifest: one JSON file that describes every token file, and checks them.

Phase 1 ends when the manifest checks pass (docs/Plan.md). The manifest records
where the data came from (repository, pinned revision, licence), which tokenizer
made it (with its checksum), and, for each token file, its SHA-256, token and
document counts and the text bytes it came from. ``verify`` re-reads every file
and compares it with that record, so a damaged or half-copied file is caught
before a GPU run trains on it.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from track3 import climbmix
from track3.atomic import sha256_file
from track3.shards import TOKEN_DTYPE, bytes_per_token, load_tokens

MANIFEST_FILE = "manifest.json"
FORMAT_VERSION = 1


def _split_totals(records: list[dict]) -> dict:
    documents = sum(r["documents"] for r in records)
    tokens = sum(r["tokens"] for r in records)
    text_bytes = sum(r["text_bytes"] for r in records)
    return {
        "files": len(records),
        "documents": documents,
        "tokens": tokens,
        "text_bytes": text_bytes,
        "bytes_per_token": round(bytes_per_token(text_bytes, tokens, documents), 4) if tokens > documents else None,
    }


def build_manifest(train: list[dict], val: list[dict], tokenizer_meta: dict, source_sha256: dict | None = None) -> dict:
    """Assemble the manifest from the per-file statistics that ``tokenize_parquet`` returned.

    ``source_sha256`` maps each parquet file name to its checksum from the download.
    """
    train_sources = {r["source"] for r in train}
    val_sources = {r["source"] for r in val}
    if train_sources & val_sources:
        raise ValueError(f"shards in both splits: {sorted(train_sources & val_sources)}")
    source_sha256 = source_sha256 or {}
    for r in [*train, *val]:
        if r["source"] in source_sha256:
            r["source_sha256"] = source_sha256[r["source"]]
    return {
        "format_version": FORMAT_VERSION,
        "dataset": {
            "repo": climbmix.REPO,
            "revision": climbmix.REVISION,
            "source": climbmix.SOURCE_DATASET,
            "license": climbmix.LICENSE,
        },
        "token_dtype": np.dtype(TOKEN_DTYPE).name,
        "tokenizer": tokenizer_meta,
        "splits": {
            "train": {"totals": _split_totals(train), "files": sorted(train, key=lambda r: r["file"])},
            "val": {"totals": _split_totals(val), "files": sorted(val, key=lambda r: r["file"])},
        },
    }


def verify(data_dir: str | os.PathLike, manifest: dict, hash_files: bool = True) -> list[str]:
    """Check every token file against the manifest. Returns problems; empty means it passed.

    Checks: the file exists; its size is two bytes per recorded token; its SHA-256
    matches; it starts with <|bos|>; it has exactly one <|bos|> per document; and
    no token ID is outside the vocabulary.
    """
    data_dir = Path(data_dir)
    vocab_size = manifest["tokenizer"]["vocab_size"]
    bos_id = manifest["tokenizer"]["special_tokens"]["<|bos|>"]
    itemsize = np.dtype(manifest["token_dtype"]).itemsize
    problems: list[str] = []
    for split, entry in manifest["splits"].items():
        files = entry["files"]
        if not files:
            problems.append(f"{split}: no files")
        if entry["totals"] != _split_totals(files):
            problems.append(f"{split}: totals don't match the files")
        for r in files:
            path = data_dir / r["file"]
            if not path.exists():
                problems.append(f"{split}/{r['file']}: missing")
                continue
            if path.stat().st_size != r["tokens"] * itemsize:
                problems.append(f"{split}/{r['file']}: {path.stat().st_size} bytes, expected {r['tokens'] * itemsize}")
                continue
            if hash_files and sha256_file(path) != r["sha256"]:
                problems.append(f"{split}/{r['file']}: SHA-256 differs from the manifest")
                continue
            arr = load_tokens(path)
            if len(arr) == 0 or arr[0] != bos_id:
                problems.append(f"{split}/{r['file']}: doesn't start with <|bos|>")
            n_bos = int(np.count_nonzero(arr == bos_id))
            if n_bos != r["documents"]:
                problems.append(f"{split}/{r['file']}: {n_bos} <|bos|> tokens for {r['documents']} documents")
            if int(arr.max()) >= vocab_size:
                problems.append(f"{split}/{r['file']}: token ID {int(arr.max())} outside the vocabulary")
    val_sources = {r["source"] for r in manifest["splits"]["val"]["files"]}
    if val_sources and val_sources != {climbmix.shard_name(climbmix.VAL_SHARD)}:
        problems.append(f"val split uses {sorted(val_sources)}, expected {climbmix.shard_name(climbmix.VAL_SHARD)}")
    return problems
