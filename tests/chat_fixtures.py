"""Small parquet files in the layout of each chat dataset, and a record for them, for the chat tests."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from track3.atomic import sha256_file

REV = "0" * 40

SMOLTALK = [{"messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": f"Hi {i}"},
                          {"role": "assistant", "content": f"Hello {i}."}]} for i in range(6)]
MMLU = [{"question": f"What is {i} + 1?", "subject": "elementary_mathematics",
         "choices": [str(i), str(i + 1), str(i + 2), str(i + 3)], "answer": 1} for i in range(8)]
GSM8K = [{"question": "Tom has 12 boxes of 3 apples. How many apples?",
          "answer": "He has 12*3 = <<12*3=36>>36 apples.\n#### 36"} for _ in range(4)]
ARC = [{"id": f"q{i}", "question": f"Pick {'ABCD'[i % 4]}", "choices": {"text": ["a", "b", "c", "d"], "label": list("ABCD")},
        "answerKey": "ABCD"[i % 4]} for i in range(8)]
HUMANEVAL = [{"task_id": "HumanEval/0", "prompt": "def add(a, b):\n    \"\"\"Add two numbers.\"\"\"\n",
              "canonical_solution": "    return a + b\n", "entry_point": "add",
              "test": "def check(candidate):\n    assert candidate(2, 3) == 5\n"}]

PREFS = [{"prompt": f"Say something kind {i}", "prompt_id": str(i),
           "chosen": [{"role": "user", "content": f"Say something kind {i}"}, {"role": "assistant", "content": "You did well today."}],
           "rejected": [{"role": "user", "content": f"Say something kind {i}"}, {"role": "assistant", "content": "No."}],
           "messages": [], "score_chosen": 8.0, "score_rejected": 8.0 if i % 5 == 4 else 2.0} for i in range(20)]

SPLITS = {
    "HuggingFaceTB/smol-smoltalk|default|train": SMOLTALK,
    "HuggingFaceTB/smol-smoltalk|default|test": SMOLTALK[:3],
    "cais/mmlu|all|auxiliary_train": MMLU,
    "cais/mmlu|all|test": MMLU,
    "openai/gsm8k|main|train": GSM8K,
    "openai/gsm8k|main|test": GSM8K,
    "allenai/ai2_arc|ARC-Easy|test": ARC,
    "allenai/ai2_arc|ARC-Challenge|test": ARC,
    "openai/openai_humaneval|openai_humaneval|test": HUMANEVAL,
    "HuggingFaceH4/ultrafeedback_binarized|default|train_prefs": PREFS,
    "HuggingFaceH4/ultrafeedback_binarized|default|test_prefs": PREFS[:10],
}


def make_hub(root: Path) -> tuple[Path, Path]:
    """A fake Hugging Face tree under ``root/hub`` (served as file://) and its record; returns (hub, record)."""
    hub = root / "hub"
    record = {"splits": {}}
    for key, rows in SPLITS.items():
        repo, subset, split = key.split("|")
        rel = f"{subset}/{split}/0000.parquet"
        path = hub / repo / "resolve" / REV / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows), path)
        record["splits"][key] = {"parquet_revision": REV, "files": [
            {"path": rel, "bytes": path.stat().st_size, "sha256": sha256_file(path)}]}
    record_path = root / "chat_data.json"
    record_path.write_text(json.dumps(record))
    return hub, record_path
