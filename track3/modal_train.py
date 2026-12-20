"""Phases 3–5 on Modal: training runs on one node of 8 H100s.

Run from the repository root. docs/Runbook.md has the full procedure for each
phase, the numbers that mean pass or fail, and what to do when one fails.

    m run --detach -m track3.modal_train --preset smoke                 # Phase 3, 300 steps at depth 12
    m run --detach -m track3.modal_train --preset pilot                 # Phase 3, 200 steps at depth 24, in two calls
    m run --detach -m track3.modal_train --preset rehearsal             # Phase 4, depth 12, whole schedule
    m run --detach -m track3.modal_train --preset rehearsal --run rehearsal-d12-gate-on --overrides '{"head_gate": true}'
    m run --detach -m track3.modal_train --preset full                  # Phase 5, depth 24

    m run -m track3.modal_train --action stop --run pilot-d24           # stop cleanly, with a checkpoint
    m run -m track3.modal_train --action status --run pilot-d24         # summary and the last metrics

Each run lives in ``/vol/runs/<run>`` on the Volume: ``checkpoints/``,
``metrics.jsonl``, ``summary.json`` and the config it ran with. Starting a run
whose directory already has a checkpoint **resumes** it, so after a failure or a
stop, the same command carries on where it left off.

**Costs.** One call bills the whole node, about USD 38 an hour, from container start
to finish, compile and evaluation included. Every preset has a cost cap
(``--max-usd``), turned into a time limit for that call: when it is reached, the
run saves a checkpoint and stops. The cap is per call, so set the Modal workspace's
spending limit too (docs/Plan.md, Phase 0).

The GPU type is pinned (``H100!``) so Modal doesn't swap in H200s and change the
measurements.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

from track3.config import TrainConfig

APP_NAME = "cs336-track3-train"
VOLUME_NAME = "cs336-track3"
VOL = "/vol"
TOKENS = f"{VOL}/climbmix/tokens"
TOKENIZER = f"{VOL}/climbmix/tokenizer"
RUNS = f"{VOL}/runs"
GPU = "H100!:8"
N_GPUS = 8
USD_PER_HOUR = 38.0  # docs/Plan.md's planning number for the node, CPU and memory included
CONTROL = "cs336-track3-control"  # a modal.Dict: "stop:<run>" -> True asks that run to stop
CALL_TIMEOUT = 24 * 60 * 60

# Shared by every preset: the real data, FlashAttention-3, torch.compile, bfloat16.
BASE = {
    "data_dir": TOKENS, "tokenizer_dir": TOKENIZER, "attention_backend": "fa3", "compile": True,
    "compute_dtype": "bfloat16", "usd_per_hour": USD_PER_HOUR, "stall_seconds": 900,
}

# run: the default run name; calls: max_steps for each call in turn (None = to the end
# or the cap); max_usd: the cost cap per call. See docs/Plan.md for each phase.
PRESETS = {
    # Phase 3 a: does everything work on the node? Depth 12, 300 of its 1,995 steps, about 10 minutes.
    "smoke": {"run": "smoke-d12", "calls": [300], "max_usd": 8.0,
              "config": {"depth": 12, "device_batch_size": 32, "eval_every": 100, "checkpoint_minutes": 5}},
    # Phase 3 b: 200 steps at the target depth, stopped and resumed across two calls,
    # to measure throughput, MFU and memory, and project the full run's cost.
    "pilot": {"run": "pilot-d24", "calls": [100, 200], "max_usd": 10.0,
              "config": {"depth": 24, "device_batch_size": 16, "eval_every": 100, "checkpoint_minutes": 1e9}},
    # Phase 4: depth 12, the whole schedule; run twice, head gate off then on.
    "rehearsal": {"run": "rehearsal-d12-gate-off", "calls": [None], "max_usd": 17.0,
                  "config": {"depth": 12, "device_batch_size": 32, "eval_every": 250, "checkpoint_minutes": 20}},
    # Phase 5: depth 24 to GPT-2 XL's CORE. Set --max-usd from the pilot's projection.
    "full": {"run": "full-d24", "calls": [None], "max_usd": 170.0,
             "config": {"depth": 24, "device_batch_size": 16, "eval_every": 250, "checkpoint_minutes": 30}},
}


def build_configs(preset: str, run: str = "", overrides: dict | None = None, max_usd: float = 0.0) -> list[dict]:
    """The trainer config for each call of a preset (checked against TrainConfig)."""
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}; choose from {sorted(PRESETS)}")
    p = PRESETS[preset]
    run = run or p["run"]
    usd = max_usd if max_usd > 0 else p["max_usd"]
    # Keep ~10% of the cap for container start, the final checkpoint and evaluation.
    minutes = 0.9 * usd / USD_PER_HOUR * 60
    configs = []
    for max_steps in p["calls"]:
        cfg = {**BASE, **p["config"], "run": run, "out_dir": f"{RUNS}/{run}", "time_limit_minutes": minutes,
               "max_steps": -1 if max_steps is None else max_steps, **(overrides or {})}
        TrainConfig.from_dict(cfg)  # fail here, on your machine, not on the paid node
        configs.append(cfg)
    return configs


app = modal.App(APP_NAME)
gpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.8.0", index_url="https://download.pytorch.org/whl/cu128")
    .uv_pip_install("numpy==2.5.4", "pyarrow==22.0.0", "tokenizers==0.23.3", "kernels==0.19.3")
    .env({"HF_HUB_DISABLE_TELEMETRY": "1", "PYTHONUNBUFFERED": "1"})
    .add_local_python_source("track3")
)
cpu_image = modal.Image.debian_slim(python_version="3.12").uv_pip_install("numpy==2.5.4").add_local_python_source("track3")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
control = modal.Dict.from_name(CONTROL, create_if_missing=True)


@app.function(image=gpu_image, gpu=GPU, volumes={VOL: volume}, timeout=CALL_TIMEOUT, retries=0)
def train(cfg: dict) -> dict:
    """One call: start 8 training processes with torchrun and watch them."""
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "STOP").unlink(missing_ok=True)  # a stop request belongs to the call it was made for
    control.pop(f"stop:{cfg['run']}", None)  # clear an old request
    config_path = out / "launch.json"
    config_path.write_text(json.dumps(cfg, indent=2))
    print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"],
                         capture_output=True, text=True).stdout, flush=True)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={N_GPUS}", "-m", "track3.trainer", "--config", str(config_path)]
    proc = subprocess.Popen(cmd, env=env)
    last_commit = time.time()
    while proc.poll() is None:
        time.sleep(20)
        if control.get(f"stop:{cfg['run']}", False):
            (out / "STOP").touch()  # the trainer checks for it before every step
        if time.time() - last_commit > 600:
            volume.commit()  # persist checkpoints as they appear
            last_commit = time.time()
    volume.commit()
    summary_path = out / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    if proc.returncode != 0:
        raise RuntimeError(f"training exited with code {proc.returncode} (3 = stall guard); "
                           f"the same command resumes from the last checkpoint")
    return summary


@app.function(image=cpu_image, timeout=CALL_TIMEOUT)
def driver(configs: list[dict]) -> list[dict]:
    """Runs a preset's calls one after another, in the cloud, so --detach can close your terminal."""
    results = []
    for i, cfg in enumerate(configs, 1):
        print(f"call {i} of {len(configs)}: run {cfg['run']}, max_steps {cfg['max_steps']}", flush=True)
        summary = train.remote(cfg)
        print(json.dumps(summary, indent=2), flush=True)
        results.append(summary)
        if summary.get("stop_reason") not in ("done", "max_steps"):
            print(f"stopped: {summary.get('stop_reason')}; not starting further calls", flush=True)
            break
    return results


@app.function(image=cpu_image, volumes={VOL: volume}, timeout=600)
def status(run: str, last: int = 5) -> dict:
    out = Path(RUNS) / run
    if not out.exists():
        return {"run": run, "exists": False}
    lines = (out / "metrics.jsonl").read_text().splitlines() if (out / "metrics.jsonl").exists() else []
    records = [json.loads(ln) for ln in lines]
    checkpoints = sorted(p.name for p in (out / "checkpoints").glob("step_*")) if (out / "checkpoints").exists() else []
    summary = json.loads((out / "summary.json").read_text()) if (out / "summary.json").exists() else None
    return {"run": run, "checkpoints": checkpoints, "summary": summary,
            "last_steps": [r for r in records if "loss" in r][-last:],
            "validation": [r for r in records if "val_bpb" in r][-last:]}


@app.local_entrypoint()
def main(preset: str = "smoke", run: str = "", action: str = "train", overrides: str = "", max_usd: float = 0.0):
    if action == "stop":
        name = run or PRESETS[preset]["run"]
        control[f"stop:{name}"] = True
        print(f"asked {name} to stop; it saves a checkpoint and exits within a step or two (checked every 20 s)")
        return
    if action == "status":
        print(json.dumps(status.remote(run or PRESETS[preset]["run"]), indent=2))
        return
    if action != "train":
        raise ValueError("--action is train, stop or status")
    configs = build_configs(preset, run, json.loads(overrides) if overrides else None, max_usd)
    first = configs[0]
    print(f"{preset}: run {first['run']}, depth {first['depth']}, {len(configs)} call(s), "
          f"cap USD {first['time_limit_minutes'] / 0.9 / 60 * USD_PER_HOUR:.0f} per call "
          f"({first['time_limit_minutes']:.0f} min of training)")
    for summary in driver.remote(configs):
        print(json.dumps({k: summary.get(k) for k in ("run", "step", "finished", "stop_reason", "val_bpb",
                                                      "median_step_seconds", "peak_memory_gb",
                                                      "wall_seconds_this_call")}, indent=2))
