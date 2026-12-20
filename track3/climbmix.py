"""The pretraining data: NVIDIA ClimbMix, through nanochat's repack.

ClimbMix is a 400B-token pretraining mixture from NVIDIA
(huggingface.co/datasets/nvidia/Nemotron-ClimbMix), released as GPT-2 token IDs.
nanochat decoded it back to text and reshuffled it into 6,543 parquet shards of
about 92 MB each (huggingface.co/datasets/karpathy/climbmix-400b-shuffle).
Each shard holds about 86,000 documents in one column, ``text``.

Licence: NVIDIA's terms, CC BY-NC 4.0, apply to the data whatever the repack is
tagged, so Track 3's weights are released under CC BY-NC 4.0 (docs/Plan.md,
"Data licence").

Split: like nanochat, the last shard (shard_06542) is the validation shard and
never used for training. Using the same shard keeps our validation bits per byte
comparable with nanochat's.
"""

from __future__ import annotations

import hashlib
import os
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import pyarrow.parquet as pq

from track3.atomic import atomic_path, sha256_file

REPO = "karpathy/climbmix-400b-shuffle"
# Pinned commit of the repack, so every download gets the same bytes.
REVISION = "915333b4f8b8684f39aeaafea600fea6f43fb703"
SOURCE_DATASET = "nvidia/Nemotron-ClimbMix"
LICENSE = "CC BY-NC 4.0"

NUM_SHARDS = 6543
VAL_SHARD = NUM_SHARDS - 1  # shard_06542, as in nanochat
TEXT_COLUMN = "text"


def shard_name(index: int) -> str:
    if not 0 <= index < NUM_SHARDS:
        raise ValueError(f"shard index {index} outside 0..{NUM_SHARDS - 1}")
    return f"shard_{index:05d}.parquet"


def shard_url(index: int) -> str:
    return f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{shard_name(index)}"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def expected_sha256(index: int, timeout: float = 60) -> str:
    """The shard's SHA-256 as Hugging Face reports it, before any download.

    The Hub answers a request for a stored file with a redirect to its CDN, and
    puts the file's SHA-256 in the ``X-Linked-ETag`` header of that redirect.
    """
    opener = urllib.request.build_opener(_NoRedirect)
    request = urllib.request.Request(shard_url(index), method="HEAD")
    try:
        response = opener.open(request, timeout=timeout)
        headers = response.headers
    except urllib.error.HTTPError as e:  # the 302 arrives as an "error"
        if e.code not in (301, 302, 303, 307, 308):
            raise
        headers = e.headers
    etag = headers.get("X-Linked-ETag") or headers.get("ETag")
    if not etag:
        raise RuntimeError(f"no checksum header for {shard_name(index)}")
    etag = etag.strip().removeprefix("W/").strip('"')
    if len(etag) != 64:
        raise RuntimeError(f"unexpected checksum header for {shard_name(index)}: {etag!r}")
    return etag


def download_shard(index: int, dest_dir: str | os.PathLike, retries: int = 5, timeout: float = 120) -> dict:
    """Download one shard into ``dest_dir`` and check its SHA-256.

    Skips the download if a file with the right checksum is already there. The
    file appears under its final name only once complete and checked.
    """
    dest = Path(dest_dir) / shard_name(index)
    want = expected_sha256(index)
    if dest.exists() and sha256_file(dest) == want:
        return {"shard": shard_name(index), "sha256": want, "bytes": dest.stat().st_size, "skipped": True}

    for attempt in range(1, retries + 1):
        try:
            h = hashlib.sha256()
            with atomic_path(dest) as tmp:
                with urllib.request.urlopen(shard_url(index), timeout=timeout) as r, open(tmp, "wb") as f:
                    while block := r.read(1 << 20):
                        h.update(block)
                        f.write(block)
                if h.hexdigest() != want:
                    raise RuntimeError(f"{shard_name(index)}: SHA-256 {h.hexdigest()} != expected {want}")
            return {"shard": shard_name(index), "sha256": want, "bytes": dest.stat().st_size, "skipped": False}
        except Exception as e:
            if attempt == retries:
                raise
            wait = 2**attempt
            print(f"{shard_name(index)}: attempt {attempt} failed ({e}); retrying in {wait}s")
            time.sleep(wait)
    raise AssertionError("unreachable")


def iter_text_batches(parquet_path: str | os.PathLike) -> Iterator[list[str]]:
    """Yield the shard's documents, one parquet row group (about 1,024 documents) at a time."""
    f = pq.ParquetFile(parquet_path)
    for i in range(f.num_row_groups):
        yield f.read_row_group(i, columns=[TEXT_COLUMN]).column(TEXT_COLUMN).to_pylist()


def iter_capped_texts(parquet_paths, max_chars: int, doc_cap: int) -> Iterator[str]:
    """Documents for tokenizer training, as nanochat feeds them.

    Each document is cut to ``doc_cap`` characters, and the stream stops once
    ``max_chars`` characters have been yielded.
    """
    seen = 0
    for path in parquet_paths:
        for batch in iter_text_batches(path):
            for text in batch:
                text = text[:doc_cap]
                yield text
                seen += len(text)
                if seen >= max_chars:
                    return
