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
    m run -m track3.modal_train --action core --run full-d24            # CORE on the latest checkpoint
    m run --detach -m track3.modal_train --preset sft                   # Phase 6: SFT of full-d24
    m run --detach -m track3.modal_train --preset dpo                   # Phase 6: DPO of sft-d24
    m run -m track3.modal_train --action chatcore --run sft-d24         # ChatCORE on all problems
    m run -m track3.modal_train --action export --run dpo-d24           # float16 for a T4, /vol/exports/dpo-d24

**Closing the terminal.** The launch hands the run to Modal with ``spawn`` and prints
its function call ID; from then on nothing depends on your terminal, so with ``--detach``
you can close it or stop the Codespace. (Until December 20 the launcher waited on the
call with ``.remote()``: stopping the Codespace then cancelled the full run at step 342.)
To test this cheaply, without GPUs:

    m run --detach -m track3.modal_train --action detach-test       # 6 minutes on a CPU; stop the Codespace now
    m run -m track3.modal_train --action status --run _detach_test  # later: summary.finished is true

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

from track3.config import DPOConfig, SFTConfig, TrainConfig

APP_NAME = "cs336-track3-train"
VOLUME_NAME = "cs336-track3"
VOL = "/vol"
TOKENS = f"{VOL}/climbmix/tokens"
TOKENIZER = f"{VOL}/climbmix/tokenizer"
EVAL_BUNDLE = f"{VOL}/eval_bundle"  # put there by: m run -m track3.modal_data --stage eval-bundle
RUNS = f"{VOL}/runs"
CHAT_DATA = f"{VOL}/chat_data"  # put there by: m run -m track3.modal_data --stage chat-data
EXPORTS = f"{VOL}/exports"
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

# Phase 6 presets start from another run's checkpoints and train on the chat data.
CHAT_BASE = {"tokenizer_dir": TOKENIZER, "data_dir": CHAT_DATA, "attention_backend": "fa3",
             "usd_per_hour": USD_PER_HOUR, "stall_seconds": 900}
MODULES = {"track3.trainer": (TrainConfig, BASE), "track3.sft": (SFTConfig, CHAT_BASE), "track3.dpo": (DPOConfig, CHAT_BASE)}

# run: the default run name; module: what the call runs (default track3.trainer); calls:
# max_steps for each call in turn (None = to the end or the cap); max_usd: the cost cap per
# call; reserve_minutes: kept back from the cap for the final evaluation. See docs/Plan.md.
PRESETS = {
    # Phase 3 a: does everything work on the node? Depth 12, 300 of its 1,995 steps, about 10 minutes.
    # Ends with CORE on 50 examples per task, to test that path on the node.
    "smoke": {"run": "smoke-d12", "calls": [300], "max_usd": 8.0, "reserve_minutes": 1,
              "config": {"depth": 12, "device_batch_size": 32, "eval_every": 100, "checkpoint_minutes": 5,
                         "core_bundle": EVAL_BUNDLE, "core_final_max_per_task": 50}},
    # Phase 3 b: 200 steps at the target depth, stopped and resumed across two calls,
    # to measure throughput, MFU and memory, and project the full run's cost.
    "pilot": {"run": "pilot-d24", "calls": [100, 200], "max_usd": 10.0, "reserve_minutes": 0,
              "config": {"depth": 24, "device_batch_size": 16, "eval_every": 100, "checkpoint_minutes": 1e9}},
    # Phase 4: depth 12, the whole schedule, ending with the full CORE; run twice, head gate off then on.
    "rehearsal": {"run": "rehearsal-d12-gate-off", "calls": [None], "max_usd": 17.0, "reserve_minutes": 8,
                  "config": {"depth": 12, "device_batch_size": 32, "eval_every": 250, "checkpoint_minutes": 20,
                             "core_bundle": EVAL_BUNDLE}},
    # Phase 5: depth 24 to GPT-2 XL's CORE. Set --max-usd from the pilot's projection.
    "full": {"run": "full-d24", "calls": [None], "max_usd": 170.0, "reserve_minutes": 10,
             "config": {"depth": 24, "device_batch_size": 16, "eval_every": 250, "checkpoint_minutes": 15,
                        "core_bundle": EVAL_BUNDLE}},
    # Phase 6 (optional first step): SFT of the depth-12 rehearsal model, to test SFT on the node cheaply.
    "sft-d12": {"run": "sft-d12", "module": "track3.sft", "calls": [None], "max_usd": 5.0, "reserve_minutes": 3,
                "config": {"base_checkpoint": f"{RUNS}/rehearsal-d12-gate-off/checkpoints", "compile": True,
                           "device_batch_size": 32, "total_batch_size": 524288, "checkpoint_minutes": 1e9}},
    # Phase 6: SFT of the full run, nanochat's mix, one pass; ChatCORE every 200 steps and at the end.
    # December 20: 466 steps took 24 minutes of training, and each call spends about 6 minutes compiling
    # before the first step, so the original USD 14 (15 minutes) stopped the run at step 277.
    "sft": {"run": "sft-d24", "module": "track3.sft", "calls": [None], "max_usd": 25.0, "reserve_minutes": 5,
            "config": {"base_checkpoint": f"{RUNS}/full-d24/checkpoints", "compile": True,
                       "device_batch_size": 16, "total_batch_size": 1048576, "checkpoint_minutes": 30}},
    # Phase 6: DPO of the SFT model on 20,000 UltraFeedback pairs. December 20: 312 steps in 113 s of
    # training, about 5 minutes for the call; USD 6 leaves room for start-up and the 7 validations.
    "dpo": {"run": "dpo-d24", "module": "track3.dpo", "calls": [None], "max_usd": 6.0, "reserve_minutes": 1,
            "config": {"base_checkpoint": f"{RUNS}/sft-d24/checkpoints", "pairs_per_device": 4,
                       "pairs_per_step": 64, "checkpoint_minutes": 1e9}},
}


def build_configs(preset: str, run: str = "", overrides: dict | None = None, max_usd: float = 0.0) -> list[dict]:
    """The config for each call of a preset (checked against its module's config class)."""
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}; choose from {sorted(PRESETS)}")
    p = PRESETS[preset]
    run = run or p["run"]
    usd = max_usd if max_usd > 0 else p["max_usd"]
    # Keep ~10% of the cap for container start, the final checkpoint and evaluation,
    # and the preset's reserve for CORE.
    minutes = 0.9 * usd / USD_PER_HOUR * 60 - p["reserve_minutes"]
    if minutes <= 0:
        raise ValueError(f"a cap of USD {usd} leaves no time to train")
    configs = []
    config_cls, base = MODULES[p.get("module", "track3.trainer")]
    for max_steps in p["calls"]:
        cfg = {**base, **p["config"], "run": run, "out_dir": f"{RUNS}/{run}", "time_limit_minutes": minutes,
               "max_steps": -1 if max_steps is None else max_steps, **(overrides or {})}
        config_cls.from_dict(cfg)  # fail here, on your machine, not on the paid node
        configs.append(cfg)
    return configs


app = modal.App(APP_NAME)
gpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.8.0", index_url="https://download.pytorch.org/whl/cu128")
    .uv_pip_install("numpy==2.5.4", "pyarrow==22.0.0", "tokenizers==0.23.3", "pyyaml==6.0.3", "jinja2==3.1.6",
                    "kernels==0.12.3")  # 0.12.3: loads FA3 from a model repository, as nanochat's kernel is
    .env({"HF_HUB_DISABLE_TELEMETRY": "1", "PYTHONUNBUFFERED": "1"})
    .add_local_python_source("track3")
)
cpu_image = modal.Image.debian_slim(python_version="3.12").uv_pip_install("numpy==2.5.4").add_local_python_source("track3")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
control = modal.Dict.from_name(CONTROL, create_if_missing=True)


def _latest(out: Path) -> str:
    """The name in the run's checkpoints/LATEST, or "" before the first checkpoint."""
    try:
        return (out / "checkpoints" / "LATEST").read_text().strip()
    except OSError:
        return ""


@app.function(image=gpu_image, gpu=GPU, volumes={VOL: volume}, timeout=CALL_TIMEOUT, retries=0)
def train(cfg: dict, module: str = "track3.trainer") -> dict:
    """One call: start 8 processes of ``module`` (trainer, sft or dpo) with torchrun and watch them."""
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "STOP").unlink(missing_ok=True)  # a stop request belongs to the call it was made for
    control.pop(f"stop:{cfg['run']}", None)  # clear an old request
    config_path = out / "launch.json"
    config_path.write_text(json.dumps(cfg, indent=2))
    print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"],
                         capture_output=True, text=True).stdout, flush=True)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={N_GPUS}", "-m", module, "--config", str(config_path)]
    proc = subprocess.Popen(cmd, env=env)
    last_commit, latest = time.time(), _latest(out)
    while proc.poll() is None:
        time.sleep(20)
        if control.get(f"stop:{cfg['run']}", False):
            (out / "STOP").touch()  # the trainer checks for it before every step
        # Commit when a new checkpoint is complete (LATEST is rewritten last), so a killed
        # container loses at most the steps since it; and every 10 minutes for the metrics.
        if _latest(out) != latest or time.time() - last_commit > 600:
            volume.commit()
            last_commit, latest = time.time(), _latest(out)
    volume.commit()
    summary_path = out / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    if proc.returncode != 0:
        raise RuntimeError(f"training exited with code {proc.returncode} (3 = stall guard); "
                           f"the same command resumes from the last checkpoint")
    return summary


@app.function(image=gpu_image, gpu=GPU, volumes={VOL: volume}, timeout=2 * 60 * 60, retries=0)
def core(run: str, max_per_task: int = -1, step: int = -1) -> dict:
    """CORE on a run's latest checkpoint (or ``step``), on 8 GPUs; writes core_step_NNNNNN.json."""
    ckpts = Path(RUNS) / run / "checkpoints"
    name = f"step_{step:06d}" if step >= 0 else (ckpts / "LATEST").read_text().strip()
    out = Path(RUNS) / run / f"core_{name}.json"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={N_GPUS}",
           "-m", "track3.core_eval", "--checkpoint", str(ckpts / name), "--bundle", EVAL_BUNDLE,
           "--tokenizer", TOKENIZER, "--max-per-task", str(max_per_task), "--attention-backend", "fa3",
           "--out", str(out)]
    subprocess.run(cmd, env=env, check=True)
    volume.commit()
    return json.loads(out.read_text())


@app.function(image=gpu_image, gpu=GPU, volumes={VOL: volume}, timeout=2 * 60 * 60, retries=0)
def chatcore(run: str, max_problems: int = -1) -> dict:
    """ChatCORE on a run's latest checkpoint, on 8 GPUs; writes chatcore_step_NNNNNN.json.

    HumanEval runs code the model wrote (track3/execution.py); a Modal container is a
    throwaway machine, which is where that belongs.
    """
    ckpts = Path(RUNS) / run / "checkpoints"
    name = (ckpts / "LATEST").read_text().strip()
    out = Path(RUNS) / run / f"chatcore_{name}.json"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={N_GPUS}",
           "-m", "track3.chat_eval", "--checkpoint", str(ckpts / name), "--tokenizer", TOKENIZER, "--data", CHAT_DATA,
           "--max-problems", str(max_problems), "--attention-backend", "fa3", "--out", str(out)]
    subprocess.run(cmd, env=env, check=True)
    volume.commit()
    return json.loads(out.read_text())


@app.function(image=gpu_image, cpu=4.0, memory=32768, volumes={VOL: volume}, timeout=60 * 60)
def export(run: str) -> dict:
    """The run's latest checkpoint in float16 for a T4, at /vol/exports/<run> (track3/export.py)."""
    from track3.export import export as do_export

    out = do_export(Path(RUNS) / run / "checkpoints", TOKENIZER, Path(EXPORTS) / run)
    volume.commit()
    return json.loads((out / "export.json").read_text())


# Non-preemptible: in the pilot (December 20) Modal preempted the driver and restarted it on the same
# input, and the new driver started the preset's calls again while the old training call was still
# running. For a long call that would mean two 8-GPU containers training one run. A CPU container can
# be made non-preemptible (CPU billed at 3x; GPU containers can't be); a preempted *training* call is
# restarted by Modal on the same input and resumes from the last checkpoint.
@app.function(image=cpu_image, timeout=CALL_TIMEOUT, nonpreemptible=True)
def driver(configs: list[dict], module: str = "track3.trainer") -> list[dict]:
    """Runs a preset's calls one after another, in the cloud, so --detach can close your terminal."""
    results = []
    for i, cfg in enumerate(configs, 1):
        print(f"call {i} of {len(configs)}: run {cfg['run']}, max_steps {cfg['max_steps']}", flush=True)
        summary = train.remote(cfg, module)
        print(json.dumps(summary, indent=2), flush=True)
        results.append(summary)
        if summary.get("stop_reason") not in ("done", "max_steps"):
            print(f"stopped: {summary.get('stop_reason')}; not starting further calls", flush=True)
            break
    return results


@app.function(image=cpu_image, volumes={VOL: volume}, timeout=30 * 60)
def detach_test(minutes: int = 6) -> dict:
    """No GPU: writes a line every 30 s to /vol/runs/_detach_test, then summary.json.

    Launched the same way as training (``spawn``), so it shows that a run survives your
    terminal closing: start it, stop the Codespace, and check ``summary.finished`` later.
    """
    out = Path(RUNS) / "_detach_test"
    out.mkdir(parents=True, exist_ok=True)
    for name in ("metrics.jsonl", "summary.json"):
        (out / name).unlink(missing_ok=True)
    volume.commit()
    start = time.time()
    for beat in range(minutes * 2):
        with open(out / "metrics.jsonl", "a") as f:
            f.write(json.dumps({"beat": beat, "seconds": round(time.time() - start)}) + "\n")
        volume.commit()
        time.sleep(30)
    summary = {"run": "_detach_test", "finished": True, "beats": minutes * 2, "seconds": round(time.time() - start)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    volume.commit()
    return summary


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
            "validation": [r for r in records if any(k.startswith("val_") or k in ("core", "chatcore") for k in r)][-last:]}


@app.local_entrypoint()
def main(preset: str = "smoke", run: str = "", action: str = "train", overrides: str = "", max_usd: float = 0.0,
         max_per_task: int = -1, step: int = -1):
    if action == "stop":
        name = run or PRESETS[preset]["run"]
        control[f"stop:{name}"] = True
        print(f"asked {name} to stop; it saves a checkpoint and exits within a step or two (checked every 20 s)")
        return
    if action == "status":
        print(json.dumps(status.remote(run or PRESETS[preset]["run"]), indent=2))
        return
    if action == "core":
        res = core.remote(run or PRESETS[preset]["run"], max_per_task, step)
        print(json.dumps({k: res[k] for k in ("checkpoint", "step", "core", "max_per_task")}, indent=2))
        return
    if action == "chatcore":
        res = chatcore.remote(run or PRESETS[preset]["run"], max_per_task)
        print(json.dumps({k: res.get(k) for k in ("checkpoint", "step", "chatcore", "chatcore_cat", "results")}, indent=2))
        return
    if action == "export":
        print(json.dumps(export.remote(run or PRESETS[preset]["run"]), indent=2))
        return
    if action == "detach-test":
        call = detach_test.spawn()
        print(f"started function call {call.object_id}: 6 minutes, no GPU. Stop the Codespace now, then check "
              f"later with --action status --run _detach_test (summary.finished should be true).", flush=True)
        print(json.dumps(call.get(), indent=2))
        return
    if action != "train":
        raise ValueError("--action is train, stop, status, core, chatcore, export or detach-test")
    configs = build_configs(preset, run, json.loads(overrides) if overrides else None, max_usd)
    first, module = configs[0], PRESETS[preset].get("module", "track3.trainer")
    usd = max_usd if max_usd > 0 else PRESETS[preset]["max_usd"]
    print(f"{preset} ({module}): run {first['run']}, {len(configs)} call(s), cap USD {usd:.0f} per call "
          f"({first['time_limit_minutes']:.0f} min of training)")
    # spawn, not remote: a call the terminal waits on with .remote() is cancelled when the
    # terminal goes away, even with --detach (the full run on December 20, at step 342).
    call = driver.spawn(configs, module)
    print(f"started function call {call.object_id}. It no longer needs this terminal: with --detach you can "
          f"close it or stop the Codespace now. Check it with --action status --run {first['run']}.", flush=True)
    for summary in call.get():
        print(json.dumps({k: summary.get(k) for k in ("run", "step", "finished", "stop_reason", "val_bpb", "val_loss",
                                                      "val_accuracy", "core", "chatcore", "median_step_seconds",
                                                      "peak_memory_gb", "wall_seconds_this_call")}, indent=2))
