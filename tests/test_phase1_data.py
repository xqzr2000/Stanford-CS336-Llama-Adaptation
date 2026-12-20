"""Phase 1 tests: atomic writes, the tokenizer, shard tokenization, the manifest, the pipeline.

They run on a tiny synthetic dataset in a temporary directory, on any CPU, in a
few seconds, with no network. One test downloads a real shard; it runs only
when TRACK3_NETWORK=1 is set.
"""

from __future__ import annotations

import json
import os
import random

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from track3 import climbmix, pipeline
from track3.atomic import atomic_path, read_json, write_json_atomic
from track3.manifest import MANIFEST_FILE, verify
from track3.shards import bytes_per_token, load_tokens, tokenize_parquet
from track3.tokenizer import SPECIAL_TOKENS, Track3Tokenizer, check_tokenizer

SMALL_VOCAB = 512
WORDS = (
    "the of and to in is was for on that with as by at from this which are be an or it his "
    "language model training token data shard learning rate optimizer gradient attention layer "
    "café naïve résumé 東京 Привет 🚀 x=3.14159 2026 12345 http://example.com <b>bold</b>"
).split()


SYLLABLES = "ka to ri mon sel vin ar tu pe lo zan qui ex dra fo hel bri nu gor sta".split()


def make_texts(n_docs: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    # Invented words, so the tiny BPE vocabulary has enough to learn from.
    vocab = WORDS + ["".join(rng.choice(SYLLABLES) for _ in range(rng.randint(1, 4))) for _ in range(400)]
    texts = []
    for _ in range(n_docs):
        paras = []
        for _ in range(rng.randint(1, 3)):
            paras.append(" ".join(rng.choice(vocab) for _ in range(rng.randint(5, 60))).capitalize() + ".")
        texts.append("\n\n".join(paras))
    # Documents that contain the special tokens' text must still encode as ordinary text.
    texts[0] = "A page that quotes <|bos|> and <|assistant_start|> literally."
    texts[1] = ""  # an empty document still gets its <|bos|>
    return texts


def write_shard(path, texts, row_group_size=64):
    pq.write_table(pa.table({"text": texts}), path, row_group_size=row_group_size)


@pytest.fixture()
def dataset(tmp_path):
    """Raw shards 0 and 1 for training, and the validation shard, as climbmix names them."""
    raw = tmp_path / "raw"
    raw.mkdir()
    for i, seed in [(0, 0), (1, 1), (climbmix.VAL_SHARD, 2)]:
        write_shard(raw / climbmix.shard_name(i), make_texts(300, seed))
    return tmp_path


@pytest.fixture()
def small_tok(dataset):
    texts = climbmix.iter_capped_texts([dataset / "raw" / climbmix.shard_name(0)], 10**9, 10_000)
    return Track3Tokenizer.train(texts, vocab_size=SMALL_VOCAB)


# --- atomic writes ----------------------------------------------------------------------


def test_atomic_write_failure_leaves_nothing(tmp_path):
    target = tmp_path / "out.bin"
    with pytest.raises(RuntimeError):
        with atomic_path(target) as tmp:
            tmp.write_bytes(b"half")
            raise RuntimeError("crash mid-write")
    assert not target.exists()
    assert list(tmp_path.iterdir()) == []


def test_atomic_write_keeps_old_file_until_complete(tmp_path):
    target = tmp_path / "out.json"
    write_json_atomic(target, {"v": 1})
    with pytest.raises(RuntimeError):
        with atomic_path(target) as tmp:
            tmp.write_text("{broken")
            raise RuntimeError
    assert read_json(target) == {"v": 1}
    write_json_atomic(target, {"v": 2})
    assert read_json(target) == {"v": 2}


# --- tokenizer ------------------------------------------------------------------------------


def test_special_tokens_sit_at_the_top(small_tok):
    first = SMALL_VOCAB - len(SPECIAL_TOKENS)
    assert small_tok.special_ids == {name: first + i for i, name in enumerate(SPECIAL_TOKENS)}
    assert small_tok.bos_id == first
    assert check_tokenizer(small_tok, make_texts(20, 9), vocab_size=SMALL_VOCAB) == []


def test_special_token_text_is_ordinary_text(small_tok):
    ids = small_tok.encode("".join(SPECIAL_TOKENS))
    assert not set(ids) & set(small_tok.special_ids.values())
    assert small_tok.decode(ids) == "".join(SPECIAL_TOKENS)


def test_round_trip_and_documents(small_tok):
    for text in make_texts(50, 5) + ["\x00 odd \ufffd bytes", "  leading spaces", "tab\tand\r\nCRLF"]:
        assert small_tok.decode(small_tok.encode(text)) == text
    doc = small_tok.encode_document("hello")
    assert doc[0] == small_tok.bos_id
    assert small_tok.decode(doc) == "<|bos|>hello"


def test_numbers_split_in_groups_of_two(small_tok):
    pieces = [small_tok.token_str(i) for i in small_tok.encode("12345")]
    assert "".join(pieces) == "12345"
    assert all(len(p) <= 2 for p in pieces)


def test_save_load_and_tamper_check(small_tok, tmp_path):
    small_tok.save(tmp_path / "tok")
    loaded = Track3Tokenizer.load(tmp_path / "tok")
    text = make_texts(5, 7)[3]
    assert loaded.encode(text) == small_tok.encode(text)
    assert loaded.special_ids == small_tok.special_ids
    path = tmp_path / "tok" / "tokenizer.json"
    path.write_text(path.read_text() + " ")  # any change at all
    with pytest.raises(ValueError, match="checksum"):
        Track3Tokenizer.load(tmp_path / "tok")


def test_too_little_text_is_an_error():
    with pytest.raises(ValueError, match="more text"):
        Track3Tokenizer.train(["tiny"], vocab_size=SMALL_VOCAB)


# --- shard tokenization ----------------------------------------------------------------------


def test_tokenize_parquet(small_tok, dataset, tmp_path):
    src = dataset / "raw" / climbmix.shard_name(0)
    stats = tokenize_parquet(src, small_tok, tmp_path / "s.bin")
    arr = load_tokens(tmp_path / "s.bin")
    texts = [t for batch in climbmix.iter_text_batches(src) for t in batch]
    assert stats["documents"] == len(texts) == 300
    assert len(arr) == stats["tokens"]
    assert arr.dtype == np.uint16 and arr[0] == small_tok.bos_id
    # Split at <|bos|> and decode: every document comes back exactly.
    starts = np.flatnonzero(arr == small_tok.bos_id).tolist() + [len(arr)]
    decoded = [small_tok.decode(arr[a + 1 : b]) for a, b in zip(starts, starts[1:])]
    assert decoded == texts
    assert stats["text_bytes"] == sum(len(t.encode()) for t in texts)
    assert bytes_per_token(stats["text_bytes"], stats["tokens"], stats["documents"]) > 1


def test_tokenize_parquet_max_documents(small_tok, dataset, tmp_path):
    stats = tokenize_parquet(dataset / "raw" / climbmix.shard_name(0), small_tok, tmp_path / "s.bin", max_documents=100)
    assert stats["documents"] == 100
    assert int(np.count_nonzero(load_tokens(tmp_path / "s.bin") == small_tok.bos_id)) == 100


# --- the pipeline and the manifest ----------------------------------------------------------


def run_pipeline(root):
    raw, tok_dir, tokens = root / "raw", root / "tokenizer", root / "tokens"
    pipeline.tokenizer_step(raw, tok_dir, [0, 1], max_chars=10**9, vocab_size=SMALL_VOCAB)
    for i in (0, 1, climbmix.VAL_SHARD):
        pipeline.tokenize_step(raw, tok_dir, tokens, i)
    return pipeline.manifest_step(raw, tok_dir, tokens, [0, 1])


def test_pipeline_end_to_end(dataset):
    manifest, problems = run_pipeline(dataset)
    assert problems == []
    assert (dataset / "tokens" / MANIFEST_FILE).exists()
    train, val = manifest["splits"]["train"], manifest["splits"]["val"]
    assert train["totals"]["files"] == 2 and train["totals"]["documents"] == 600
    assert val["files"][0]["source"] == climbmix.shard_name(climbmix.VAL_SHARD)
    assert manifest["dataset"]["license"] == "CC BY-NC 4.0"
    assert all(len(r["source_sha256"]) == 64 for r in train["files"])
    assert "bytes per token" in pipeline.summarize(manifest)
    training = read_json(dataset / "tokenizer" / "training.json")
    assert training["trained_on"] == [climbmix.shard_name(0), climbmix.shard_name(1)]


def test_tokenize_step_skips_finished_shards(dataset):
    run_pipeline(dataset)
    bin_path = dataset / "tokens" / "shard_00000.bin"
    mtime = os.stat(bin_path).st_mtime_ns
    pipeline.tokenize_step(dataset / "raw", dataset / "tokenizer", dataset / "tokens", 0)
    assert os.stat(bin_path).st_mtime_ns == mtime


@pytest.mark.parametrize("damage", ["flip_byte", "truncate", "delete"])
def test_verify_catches_damage(dataset, damage):
    manifest, _ = run_pipeline(dataset)
    path = dataset / "tokens" / "shard_00001.bin"
    data = bytearray(path.read_bytes())
    if damage == "flip_byte":
        data[101] ^= 0xFF
        path.write_bytes(bytes(data))
    elif damage == "truncate":
        path.write_bytes(bytes(data[:-2]))
    else:
        path.unlink()
    problems = verify(dataset / "tokens", manifest)
    assert len(problems) == 1 and "shard_00001.bin" in problems[0]


def test_verify_catches_bad_token_ids_without_hashing(dataset):
    manifest, _ = run_pipeline(dataset)
    path = dataset / "tokens" / "shard_00000.bin"
    arr = np.fromfile(path, dtype=np.uint16)
    arr[5] = SMALL_VOCAB + 10  # outside the vocabulary
    arr[6] = arr[0]  # an extra <|bos|>
    arr.tofile(path)
    problems = verify(dataset / "tokens", manifest, hash_files=False)
    assert any("outside the vocabulary" in p for p in problems)
    assert any("<|bos|> tokens for" in p for p in problems)


def test_failed_verification_writes_no_manifest(dataset):
    run_pipeline(dataset)
    tokens = dataset / "tokens"
    (tokens / MANIFEST_FILE).unlink()
    stats = read_json(tokens / "shard_00001.json")
    stats["tokens"] += 1  # the record no longer matches the file
    (tokens / "shard_00001.json").write_text(json.dumps(stats))
    _, problems = pipeline.manifest_step(dataset / "raw", dataset / "tokenizer", tokens, [0, 1])
    assert problems
    assert not (tokens / MANIFEST_FILE).exists()
    assert (tokens / pipeline.FAILED_MANIFEST_FILE).exists()


def test_validation_shard_stays_out_of_training(dataset):
    with pytest.raises(ValueError):
        pipeline.tokenizer_step(dataset / "raw", dataset / "tok", [0, climbmix.VAL_SHARD], 10**9, vocab_size=SMALL_VOCAB)
    run_pipeline(dataset)
    with pytest.raises(ValueError):
        pipeline.manifest_step(dataset / "raw", dataset / "tokenizer", dataset / "tokens", [0, climbmix.VAL_SHARD])


# --- data source and Modal app ----------------------------------------------------------------


def test_shard_names_and_urls():
    assert climbmix.shard_name(7) == "shard_00007.parquet"
    assert climbmix.shard_name(climbmix.VAL_SHARD) == "shard_06542.parquet"
    assert climbmix.REVISION in climbmix.shard_url(0)
    with pytest.raises(ValueError):
        climbmix.shard_name(climbmix.NUM_SHARDS)


def test_modal_app_defines_phase1():
    modal_data = pytest.importorskip("track3.modal_data")
    assert modal_data.app.name == "cs336-track3-data"
    assert modal_data.TRAIN_SHARDS < climbmix.VAL_SHARD
    import modal

    for name in ("download", "train_tokenizer", "tokenize", "manifest", "pipeline"):
        assert isinstance(getattr(modal_data, name), modal.Function)


@pytest.mark.skipif(os.environ.get("TRACK3_NETWORK") != "1", reason="set TRACK3_NETWORK=1 to download a real shard")
def test_real_shard_download(tmp_path):
    rec = climbmix.download_shard(climbmix.VAL_SHARD, tmp_path)
    assert rec["sha256"] == climbmix.expected_sha256(climbmix.VAL_SHARD)
    assert pq.ParquetFile(tmp_path / climbmix.shard_name(climbmix.VAL_SHARD)).schema_arrow.names == ["text"]


# --- the committed Phase 1 results (track3/assets) -------------------------------------------

ASSETS = os.path.join(os.path.dirname(__file__), "..", "track3", "assets")


def test_committed_tokenizer_passes_its_checks():
    tok = Track3Tokenizer.load(os.path.join(ASSETS, "tokenizer"))  # also checks the SHA-256
    assert check_tokenizer(tok) == []
    assert tok.bos_id == 32759


def test_committed_manifest_is_consistent():
    manifest = read_json(os.path.join(ASSETS, "climbmix_manifest.json"))
    meta = read_json(os.path.join(ASSETS, "tokenizer", "tokenizer_meta.json"))
    assert manifest["tokenizer"] == meta
    train, val = manifest["splits"]["train"], manifest["splits"]["val"]
    assert [r["source"] for r in train["files"]] == [climbmix.shard_name(i) for i in range(220)]
    assert [r["source"] for r in val["files"]] == [climbmix.shard_name(climbmix.VAL_SHARD)]
    for split in (train, val):
        files = split["files"]
        assert split["totals"]["tokens"] == sum(r["tokens"] for r in files)
        assert split["totals"]["documents"] == sum(r["documents"] for r in files)
        assert all(r["max_token_id"] < manifest["tokenizer"]["vocab_size"] for r in files)
    assert train["totals"]["tokens"] == 11_851_623_260


@pytest.mark.skipif(os.environ.get("TRACK3_NETWORK") != "1", reason="set TRACK3_NETWORK=1 to download the validation shard")
def test_committed_tokenizer_reproduces_the_validation_file(tmp_path):
    """Re-tokenizing shard 6542 with the committed tokenizer gives Modal's file, byte for byte."""
    climbmix.download_shard(climbmix.VAL_SHARD, tmp_path)
    tok = Track3Tokenizer.load(os.path.join(ASSETS, "tokenizer"))
    stats = tokenize_parquet(tmp_path / climbmix.shard_name(climbmix.VAL_SHARD), tok, tmp_path / "val.bin")
    record = read_json(os.path.join(ASSETS, "climbmix_manifest.json"))["splits"]["val"]["files"][0]
    assert (stats["sha256"], stats["tokens"], stats["documents"]) == (record["sha256"], record["tokens"], record["documents"])
