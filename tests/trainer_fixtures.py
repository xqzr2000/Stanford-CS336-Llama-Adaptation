"""Tiny token files and configs for the trainer tests (and nothing else)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from track3.atomic import read_json, write_json_atomic

ASSETS = Path(__file__).resolve().parents[1] / "track3" / "assets"
TOKENIZER_DIR = ASSETS / "tokenizer"
BOS = 32759


def make_token_dir(root: Path, n_train_files: int = 2, docs: int = 800, seed: int = 0) -> Path:
    """Token files whose documents repeat short patterns, so a tiny model can learn them fast."""
    rng = np.random.default_rng(seed)
    meta = read_json(TOKENIZER_DIR / "tokenizer_meta.json")
    root.mkdir(parents=True, exist_ok=True)
    splits = {}
    for split, n in (("train", n_train_files), ("val", 1)):
        files = []
        for f in range(n):
            parts = []
            for _ in range(docs):
                pattern = rng.integers(0, 64, size=int(rng.integers(2, 6)))
                length = int(rng.integers(8, 90))
                parts.append(np.concatenate([[BOS], np.resize(pattern, length)]))
            arr = np.concatenate(parts).astype(np.uint16)
            name = f"{split}_{f:02d}.bin"
            arr.tofile(root / name)
            files.append({"file": name, "tokens": int(arr.size), "documents": docs})
        splits[split] = {"files": files}
    write_json_atomic(root / "manifest.json", {"splits": splits, "tokenizer": {"special_tokens": meta["special_tokens"]},
                                               "token_dtype": "uint16"})
    return root


def tiny_config(tmp: Path, **over) -> dict:
    cfg = {"data_dir": str(tmp / "tokens"), "tokenizer_dir": str(TOKENIZER_DIR), "out_dir": str(tmp / "run"),
           "depth": 2, "aspect_ratio": 64, "head_dim": 64, "sequence_len": 64, "window_pattern": "SL",
           "compute_dtype": "float32", "device_batch_size": 4, "total_batch_size": 512, "num_iterations": 40,
           "lr_scale": 1.0, "weight_decay": 0.0, "eval_every": 20, "eval_tokens": 1024,
           "log_every": 1000, "checkpoint_minutes": 1e9, "stall_seconds": 0}
    cfg.update(over)
    return cfg
