"""A small eval bundle in nanochat's layout, one task of each kind, for the CORE tests."""

from __future__ import annotations

import json
from pathlib import Path

from track3.atomic import sha256_file

CORE_YAML = """icl_tasks:
-
  label: mc_task
  dataset_uri: kinds/mc.jsonl
  num_fewshot: [2]
  icl_task_type: multiple_choice
  continuation_delimiter: "\\nAnswer: "
-
  label: schema_task
  dataset_uri: kinds/schema.jsonl
  num_fewshot: [0]
  icl_task_type: schema
-
  label: lm_task
  dataset_uri: kinds/lm.jsonl
  num_fewshot: [1]
  icl_task_type: language_modeling
"""

META = """Eval Task,Task Category,Task Type,#shots,#datapoints,Random baseline,Centered Metric?,Description
mc_task,test,multiple choice,2,6,25,,"four choices"
schema_task,test,schema,0,4,50,,"two contexts"
lm_task,test,language modeling,1,5,0,,"exact match"
"""

MC = [{"query": f"Question {i}: which animal says meow?", "choices": [" cat", " dog", " cow", " owl"], "gold": i % 4}
      for i in range(6)]
SCHEMA = [{"context_options": ["The cat sat because the cat", "The cat sat because the mat"],
           "continuation": "was tired.", "gold": i % 2} for i in range(4)]
LM = [{"context": f"Count: {i} {i + 1} {i + 2}  ", "continuation": f"{i + 3}"} for i in range(5)]


def make_bundle(root: Path) -> tuple[Path, Path]:
    """Write the bundle under ``root/eval_bundle`` and a manifest for it; return both paths."""
    bundle = root / "eval_bundle"
    (bundle / "eval_data" / "kinds").mkdir(parents=True, exist_ok=True)
    (bundle / "core.yaml").write_text(CORE_YAML)
    (bundle / "eval_meta_data.csv").write_text(META)
    for name, rows in (("mc", MC), ("schema", SCHEMA), ("lm", LM)):
        (bundle / "eval_data" / "kinds" / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    files = {}
    for p in sorted(bundle.rglob("*")):
        if p.is_file():
            files[str(p.relative_to(bundle))] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
    manifest = root / "core_manifest.json"
    manifest.write_text(json.dumps({"files": files}))
    return bundle, manifest
