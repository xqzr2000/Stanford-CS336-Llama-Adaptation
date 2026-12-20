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


@dataclass
class SFTConfig:
    """Supervised fine-tuning on conversations (track3/sft.py); nanochat's chat_sft defaults."""

    base_checkpoint: str  # a step_* directory of a base run (track3/trainer.py)
    tokenizer_dir: str
    data_dir: str  # the chat datasets (track3/chat_tasks.py)
    out_dir: str
    run: str = "sft"
    load_optimizer: bool = True  # warm-start the optimizer's state from the base run (same number of processes)
    attention_backend: str = "sdpa"
    compile: bool = False
    # the mix: SmolTalk once, MMLU's auxiliary_train and GSM8K's train several times
    mmlu_epochs: int = 3
    gsm8k_epochs: int = 4
    smoltalk_stop: int = -1  # use only the first N SmolTalk conversations (-1 = all); for small runs
    # batch: rows of the base model's sequence length
    device_batch_size: int = 16
    total_batch_size: int = 524288
    num_iterations: int = -1  # -1 = one pass over the mix
    max_steps: int = -1  # stop (with a checkpoint) here; the schedule keeps its length
    time_limit_minutes: float = -1
    # learning rates: the base run's, before its batch-size scaling (nanochat inherits them), times init_lr_frac
    embedding_lr: float = EMBEDDING_LR
    unembedding_lr: float = UNEMBEDDING_LR
    matrix_lr: float = MATRIX_LR
    scalar_lr: float = SCALAR_LR
    init_lr_frac: float = 0.8
    warmup_ratio: float = 0.0
    warmdown_ratio: float = 0.5
    final_lr_frac: float = 0.0
    # evaluation and checkpoints
    eval_every: int = 200
    eval_tokens: int = 40 * 524288
    chatcore_every: int = 200  # ChatCORE on a subset; -1 = off
    chatcore_max_cat: int = -1  # problems per multiple-choice task (-1 = all)
    chatcore_max_sample: int = 24  # problems per generative task
    chatcore_max_new_tokens: int = 512
    log_every: int = 1
    checkpoint_minutes: float = 30
    stall_seconds: float = 900
    usd_per_hour: float = 38.0
    seed: int = 0

    @classmethod
    def from_dict(cls, d: dict) -> "SFTConfig":
        unknown = set(d) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**d)


@dataclass
class DPOConfig:
    """Direct preference optimisation on chosen/rejected answer pairs (track3/dpo.py).

    nanochat has no DPO; the defaults are standard starting points (beta 0.1, a small
    learning rate, one pass over a subset), meant to be checked on the tiny run first.
    """

    base_checkpoint: str  # an SFT checkpoint: both the model to train and the frozen reference
    tokenizer_dir: str
    data_dir: str
    out_dir: str
    run: str = "dpo"
    attention_backend: str = "sdpa"
    beta: float = 0.1
    max_pairs: int = 20000  # pairs from UltraFeedback's train_prefs (ties dropped), in a fixed order
    max_tokens: int = 1024  # longest chosen or rejected conversation kept
    pairs_per_device: int = 4  # pairs per process per forward pass (each pair is 2 rows)
    pairs_per_step: int = 64  # across all processes
    lr_frac: float = 0.02  # every SFT learning rate times this
    embedding_lr: float = EMBEDDING_LR
    unembedding_lr: float = UNEMBEDDING_LR
    matrix_lr: float = MATRIX_LR
    scalar_lr: float = SCALAR_LR
    warmup_ratio: float = 0.1
    max_steps: int = -1
    time_limit_minutes: float = -1
    eval_every: int = 50
    eval_pairs: int = 500  # from test_prefs
    log_every: int = 1
    checkpoint_minutes: float = 30
    stall_seconds: float = 900
    usd_per_hour: float = 38.0
    seed: int = 0

    @classmethod
    def from_dict(cls, d: dict) -> "DPOConfig":
        unknown = set(d) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**d)
