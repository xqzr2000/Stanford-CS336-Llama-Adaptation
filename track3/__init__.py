"""Track 3: a GPT-2 XL-class model trained on one Modal 8xH100 node.

All Track 3 code lives in this package, once. The Modal jobs and the walkthrough
notebook (notebooks/Track3_Walkthrough.ipynb) both import it, so the notebook
runs exactly the code that Modal runs. See docs/Plan.md for the plan.

Phase 1 (data) modules:
    atomic     write files so readers never see half-written ones
    climbmix   where the pretraining data comes from, and its download
    tokenizer  the 32,768-entry byte-level BPE with nanochat's special tokens
    shards     turn one parquet shard of text into a uint16 token file
    manifest   record every token file with its checksum, and verify them

Phase 2 (training) modules:
    model         the GPT (nanochat's architecture) and its depth dial
    attention     causal attention with sliding windows: PyTorch's, or FlashAttention-3 on H100s
    optim         Muon + AdamW (nanochat's MuonAdamW), sharded across processes
    schedule      the training horizon, batch size and schedules for a depth
    data          packing documents into training rows, resumable
    distributed   process-group setup and the averaging helpers
    checkpoint    complete-or-absent checkpoints, with resume
    train         one optimizer step with gradient accumulation
    config        a run's settings (TrainConfig), importable without PyTorch
    evaluate      validation bits per byte
    core_bundle   nanochat's CORE tasks: download and check (no PyTorch)
    core_eval     CORE, as nanochat computes it
    trainer       the training loop: logging, evaluation, checkpoints, stops and guards
    conversation  a chat as tokens, with the mask of what SFT trains on
    chat_tasks    the chat datasets (SmolTalk, MMLU, GSM8K, ARC, HumanEval), pinned (no PyTorch)
    engine        generation with a KV cache, several samples, and the calculator
    execution     running model-written code for HumanEval (nanochat's guarded subprocess)
    chat_eval     ChatCORE, as nanochat computes it
    sft           supervised fine-tuning on nanochat's conversation mix
    dpo           direct preference optimisation on UltraFeedback pairs
    export        float16 weights, config, tokenizer and model card for a T4
    chat          a conversation, turn by turn, through the engine
    modal_train   Phases 3-5 on Modal: one 8xH100 node per call, one preset per phase
"""
