"""nanochat's eval bundle: the 22 CORE tasks, downloaded and checked. No PyTorch import.

The bundle is downloaded from nanochat's address at run time and never committed:
its datasets have their own licences. ``check_bundle`` compares every file that
CORE reads with the size and SHA-256 recorded in ``track3/assets/core_bundle.json``,
so a changed or damaged file stops an evaluation before it starts.

Kept apart from track3/core_eval.py so the CPU-only Modal image (track3/modal_data.py)
can download and check the bundle without PyTorch.
"""

from __future__ import annotations

import csv
import json
import urllib.request
import zipfile
from pathlib import Path

from track3.atomic import atomic_path, read_json, sha256_file

BUNDLE_URL = "https://karpathy-public.s3.us-west-2.amazonaws.com/eval_bundle.zip"
MANIFEST = Path(__file__).parent / "assets" / "core_bundle.json"


def download_bundle(dest: str | Path, url: str = BUNDLE_URL) -> Path:
    """Download and unzip nanochat's eval bundle into ``dest/eval_bundle``, then check it."""
    dest = Path(dest)
    bundle = dest / "eval_bundle"
    if not (bundle / "core.yaml").exists():
        dest.mkdir(parents=True, exist_ok=True)
        zip_path = dest / "eval_bundle.zip"
        with atomic_path(zip_path) as tmp, urllib.request.urlopen(url, timeout=300) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(dest)
    zip_path = dest / "eval_bundle.zip"
    if zip_path.exists():
        digest = sha256_file(zip_path)
        print(f"eval_bundle.zip: {zip_path.stat().st_size:,} bytes, SHA-256 {digest}")
        if digest != read_json(MANIFEST)["zip_sha256"]:
            print("  (not the recorded zip; the files CORE reads are checked next)")
    problems = check_bundle(bundle)
    if problems:
        raise RuntimeError("eval bundle differs from the recorded one:\n" + "\n".join(problems))
    return bundle


def check_bundle(bundle: str | Path, manifest: str | Path | None = None) -> list[str]:
    """Problems with the bundle's files that CORE reads (an empty list means it matches).

    ``manifest`` defaults to the record for nanochat's bundle; tests pass their own.
    """
    bundle = Path(bundle)
    manifest = MANIFEST if manifest is None else manifest
    recorded = read_json(manifest)["files"]
    problems = []
    for rel, rec in recorded.items():
        p = bundle / rel
        if not p.exists():
            problems.append(f"{rel}: missing")
        elif p.stat().st_size != rec["bytes"] or sha256_file(p) != rec["sha256"]:
            problems.append(f"{rel}: differs (SHA-256 {sha256_file(p)})")
    return problems


def load_tasks(bundle: str | Path) -> list[dict]:
    """The 22 tasks: label, settings, random baseline (in percent), and their examples."""
    bundle = Path(bundle)
    import yaml  # only here: the Modal data image has no PyYAML

    with open(bundle / "core.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    baselines = {}
    with open(bundle / "eval_meta_data.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            baselines[row["Eval Task"]] = float(row["Random baseline"])
    tasks = []
    for task in config["icl_tasks"]:
        meta = {
            "task_type": task["icl_task_type"],
            "dataset_uri": task["dataset_uri"],
            "num_fewshot": task["num_fewshot"][0],
            "continuation_delimiter": task.get("continuation_delimiter", " "),
        }
        with open(bundle / "eval_data" / meta["dataset_uri"], encoding="utf-8") as f:
            data = [json.loads(line.strip()) for line in f]
        tasks.append({"label": task["label"], "meta": meta, "baseline": baselines[task["label"]], "data": data})
    return tasks
