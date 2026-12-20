"""Phase 1 on Modal: prepare ClimbMix on CPUs and save it to the Volume.

Run from the repository root (docs/Runbook.md, "Phase 1 · Data", has the full
procedure and the numbers that mean pass or fail):

    m run --detach -m track3.modal_data --stage all

``--stage`` is one of: download, tokenizer, tokenize, manifest, all. A stage
skips work that is already done, so re-running after a failure is safe.

``--stage eval-bundle`` (separate from ``all``) puts nanochat's CORE tasks on the
Volume at ``/vol/eval_bundle`` and checks every file CORE reads; ``--stage
chat-data`` puts the chat datasets at ``/vol/chat_data`` (track3/chat_tasks.py).

The whole pipeline runs inside one small Modal function (``pipeline``), which
calls the others. With ``--detach``, it keeps going after your terminal closes;
follow it with ``m app logs <app ID>``.

No GPU is used. Expected cost: a few US dollars, inside the Starter plan's
monthly credit (docs/Plan.md caps Phase 1 at USD 10).
"""

from __future__ import annotations

import modal

from track3 import chat_tasks, climbmix, core_bundle, pipeline as steps

APP_NAME = "cs336-track3-data"
VOLUME_NAME = "cs336-track3"
VOL = "/vol"
RAW = f"{VOL}/climbmix/raw"
TOKENIZER = f"{VOL}/climbmix/tokenizer"
TOKENS = f"{VOL}/climbmix/tokens"
EVAL = VOL  # the CORE tasks go to /vol/eval_bundle
CHAT = f"{VOL}/chat_data"  # SFT's mix and ChatCORE's tests (track3/chat_tasks.py)

# Phase 1 defaults (docs/Plan.md): 220 training shards, about 11.9B tokens at
# ~54M tokens per shard (190 at first; 30 more added on December 19, 2026); the
# tokenizer learns from the first 2B characters of the first 12 training shards,
# each document cut to 10,000 characters, as in nanochat. To add shards later, run
# the download, tokenize and manifest stages with a larger --train-shards, never
# --stage all, which would retrain the tokenizer and redo every token file.
TRAIN_SHARDS = 220
TOKENIZER_SHARDS = 12
MAX_CHARS = 2_000_000_000
DOC_CAP = 10_000
SHARDS_PER_DOWNLOAD_CALL = 10

app = modal.App(APP_NAME)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("numpy==2.5.4", "pyarrow==22.0.0", "tokenizers==0.23.3")  # the versions in uv.lock
    .add_local_python_source("track3")
)
# Volumes v2 let many containers write different files at the same time.
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
common = dict(image=image, volumes={VOL: volume})


@app.function(**common, cpu=2.0, memory=2048, timeout=60 * 60, retries=2, max_containers=20)
def download(indices: list[int]) -> list[dict]:
    records = steps.download_step(indices, RAW)
    volume.commit()
    return records


@app.function(**common, cpu=16.0, memory=32768, timeout=2 * 60 * 60)
def train_tokenizer(train_indices: list[int], max_chars: int, doc_cap: int) -> dict:
    volume.reload()
    record = steps.tokenizer_step(RAW, TOKENIZER, train_indices, max_chars, doc_cap)
    volume.commit()
    return record


@app.function(**common, cpu=4.0, memory=8192, timeout=60 * 60, retries=2, max_containers=40)
def tokenize(index: int) -> dict:
    volume.reload()
    stats = steps.tokenize_step(RAW, TOKENIZER, TOKENS, index)
    volume.commit()
    return stats


@app.function(**common, cpu=8.0, memory=8192, timeout=2 * 60 * 60)
def manifest(train_indices: list[int], val_index: int) -> dict:
    volume.reload()
    m, problems = steps.manifest_step(RAW, TOKENIZER, TOKENS, train_indices, val_index)
    volume.commit()
    return {"summary": steps.summarize(m), "problems": problems}


@app.function(**common, cpu=2.0, memory=2048, timeout=30 * 60)
def eval_bundle() -> list[str]:
    """nanochat's CORE tasks onto the Volume, checked file by file (track3/core_bundle.py)."""
    bundle = core_bundle.download_bundle(EVAL)
    volume.commit()
    return sorted(p.name for p in bundle.iterdir())


@app.function(**common, cpu=2.0, memory=4096, timeout=60 * 60)
def chat_data() -> dict:
    """The chat datasets onto the Volume (about 1.3 GB), every file checked by SHA-256."""
    paths = chat_tasks.download_all(CHAT)
    problems = chat_tasks.check_chat_data(CHAT)
    volume.commit()
    if problems:
        raise RuntimeError("chat data differs from track3/assets/chat_data.json:\n" + "\n".join(problems))
    return {"files": len(paths), "bytes": sum(p.stat().st_size for p in paths)}


@app.function(**common, cpu=0.25, memory=512, timeout=6 * 60 * 60)
def pipeline(stage: str, train_shards: int, tokenizer_shards: int, max_chars: int, doc_cap: int) -> None:
    train = list(range(train_shards))
    val = climbmix.VAL_SHARD
    stages = ["download", "tokenizer", "tokenize", "manifest"] if stage == "all" else [stage]

    if "download" in stages:
        wanted = [*train, val]
        chunks = [wanted[i : i + SHARDS_PER_DOWNLOAD_CALL] for i in range(0, len(wanted), SHARDS_PER_DOWNLOAD_CALL)]
        records = [r for batch in download.map(chunks) for r in batch]
        print(f"[download] {len(records)} shards, {sum(r['bytes'] for r in records) / 1e9:.1f} GB on the Volume")

    if "tokenizer" in stages:
        rec = train_tokenizer.remote(train[:tokenizer_shards], max_chars, doc_cap)
        print(f"[tokenizer] trained on {len(rec['trained_on'])} shards in {rec['train_seconds']} s; "
              f"special IDs {min(rec['special_tokens'].values())}..{max(rec['special_tokens'].values())}")

    if "tokenize" in stages:
        done = 0
        for stats in tokenize.map([*train, val], order_outputs=False):
            done += 1
            if done % 20 == 0 or done == len(train) + 1:
                print(f"[tokenize] {done}/{len(train) + 1} shards done (last: {stats['file']}, {stats['tokens']:,} tokens)")

    if "manifest" in stages:
        result = manifest.remote(train, val)
        print("[manifest]\n" + result["summary"])
        if result["problems"]:
            print("[manifest] FAILED, see tokens/manifest.failed.json:")
            for p in result["problems"]:
                print("  - " + p)
            raise RuntimeError("manifest verification failed")
        print("[manifest] all checks passed; tokens/manifest.json written")


@app.local_entrypoint()
def main(
    stage: str = "all",
    train_shards: int = TRAIN_SHARDS,
    tokenizer_shards: int = TOKENIZER_SHARDS,
    max_chars: int = MAX_CHARS,
    doc_cap: int = DOC_CAP,
):
    if stage == "chat-data":  # Phase 2 part 6: SFT's mix and ChatCORE's tests; not part of "all"
        print("chat datasets on the Volume, all files checked:", chat_data.remote())
        return
    if stage == "eval-bundle":  # Phase 2 part 5: CORE's tasks, a 26 MB zip; not part of "all"
        print("eval bundle on the Volume, all files checked:", eval_bundle.remote())
        return
    if stage not in ("download", "tokenizer", "tokenize", "manifest", "all"):
        raise SystemExit(f"unknown stage {stage!r}")
    if not 0 < tokenizer_shards <= train_shards < climbmix.VAL_SHARD:
        raise SystemExit("need 0 < tokenizer_shards <= train_shards < 6542")
    # spawn, not remote: a call the terminal waits on is cancelled if the terminal goes away,
    # even with --detach (track3/modal_train.py). The log is in the app's logs either way.
    call = pipeline.spawn(stage, train_shards, tokenizer_shards, max_chars, doc_cap)
    print(f"started function call {call.object_id}; with --detach you can close this terminal now", flush=True)
    call.get()
