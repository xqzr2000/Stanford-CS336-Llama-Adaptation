"""Training-run settings, with no PyTorch import.

Kept apart from track3/trainer.py so the Modal launcher (track3/modal_train.py) can
check a run's settings on your machine, where ``uv run modal`` has no PyTorch,
before anything is billed.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields

# nanochat's base_train.py defaults (before the batch-size learning-rate scaling in track3/schedule.py).
EMBEDDING_LR = 0.3
UNEMBEDDING_LR = 0.008
MATRIX_LR = 0.02
SCALAR_LR = 0.5
WEIGHT_DECAY = 0.28

H100_BF16_FLOPS = 989e12  # dense bfloat16 peak of one H100 SXM


@dataclass
class TrainConfig:
    # where things are
    data_dir: str  # token files and their manifest.json
    tokenizer_dir: str
    out_dir: str  # checkpoints/, metrics.jsonl, summary.json, STOP
    run: str = "dev"
    # the model
    depth: int = 12
    aspect_ratio: int = 64
    head_dim: int = 128
    sequence_len: int = 2048
    window_pattern: str = "SSSL"
    head_gate: bool = False
    compute_dtype: str = "bfloat16"
    attention_backend: str = "sdpa"
    compile: bool = False
    # how much to train
    param_data_ratio: float = 9.5
    total_batch_size: int = -1  # tokens per step across all processes; -1 = nanochat's rule for this depth
    num_iterations: int = -1  # -1 = from the ratio; sets the schedule's length
    max_steps: int = -1  # stop (with a checkpoint) after this many steps, keeping the schedule's length
    time_limit_minutes: float = -1
    device_batch_size: int = 16  # rows of sequence_len per process per forward pass
    # learning rates before the batch-size scaling
    embedding_lr: float = EMBEDDING_LR
    unembedding_lr: float = UNEMBEDDING_LR
    matrix_lr: float = MATRIX_LR
    scalar_lr: float = SCALAR_LR
    lr_scale: float = -1  # -1 = nanochat's sqrt(batch / 2**19); tiny test runs set 1.0 so they learn
    weight_decay: float = -1  # Muon's weight decay at step 0; -1 = nanochat's rule for this depth and batch
    # evaluation, logging, checkpoints
    eval_every: int = 250
    eval_tokens: int = 10 * 2**20
    log_every: int = 1
    checkpoint_minutes: float = 30
    keep_checkpoints: int = 1
    milestones: list[int] = field(default_factory=list)
    # CORE (track3/core_eval.py); off unless core_bundle names an eval_bundle directory
    core_bundle: str = ""
    core_every: int = -1  # also every this many steps, on a subset; -1 = only at the end
    core_max_per_task: int = 500  # examples per task for those (nanochat's default)
    core_final_max_per_task: int = -1  # at the end: -1 = every example, as nanochat's leaderboard
    # guards
    spike_factor: float = 3.0
    spike_patience: int = 3
    max_rollbacks: int = 3
    stall_seconds: float = 900
    slow_step_factor: float = 1.5
    # accounting
    peak_flops: float = H100_BF16_FLOPS
    usd_per_hour: float = 38.0  # for the whole node, CPU and memory included
    seed: int = 0
    debug_nan_step: int = -1  # tests only: poison the weights at this step, once

    @classmethod
    def from_dict(cls, d: dict) -> "TrainConfig":
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**d)
