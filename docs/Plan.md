# Project plan: a GPT-2 XL-class model on Modal

Train a GPT-2 XL-class language model from random weights on one Modal 8×H100 node, then fine-tune it into a small chat model. The target is **GPT-2 XL's capability, not its exact recipe**: a DCLM CORE score of at least **0.2565**, the score of OpenAI's 1.5B GPT-2, reached with a modern training recipe for a small fraction of the classic cost.

This is Track 3. Tracks 1 and 2 (TinyStories and the 124M FineWeb-Edu model) run on Colab, and so does SST-5 fine-tuning of the 124M model ([plan](SST5-Plan.md)). Post-training happens only here, in Phase 6: small-scale SFT and DPO on the 124M model were dropped on December 4, 2026, because what they would teach is mostly specific to that model.

**Status: paused (December 2026), before any Track 3 code or paid run.** The reason is money and time: GPT-2 XL's score was a learning milestone, not a model I needed, and at this budget the run would produce a ~1.4B model far weaker than open models of its size, a cost I can't justify for what it would teach right now. The budget goes to [SmolOCR](https://github.com/xqzr2000/Russells_SmolOCR) instead, which builds on the pretrained SmolLM2-1.7B. The [README](../README.md#3-track-3-a-gpt-2-xl-level-model-paused) and the [learning log](Learning-Progress.md) record the decision. The plan below is kept as written, ready if Track 3 resumes: the code would follow one phase at a time, each in its own pull request.

Outside findings that could change this plan are collected in the [Track 3 research notes](Track3-Research.md), as proposals to apply if Track 3 resumes.

## Why GPT-2 XL

*Moved here from the README when Track 3 was paused, as written while it was planned.*

[GPT-2 XL](https://openai.com/index/gpt-2-1-5b-release/), the roughly **1.5-billion-parameter** model OpenAI released in **November 2019**, feels like a meaningful milestone to aim for. Its [paper](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) showed that a model trained only to **predict the next token** of web text starts doing tasks it was never trained for: answering questions, translating, summarizing. If you add "TL;DR:" after a news article, the model will continue with a summary, because that pattern appears all over the web. The results were rough, but they improved steadily as the models grew, and the 1.5B model was the largest and best of the family. It was an early glimpse of what researchers would call [emergent abilities](https://arxiv.org/abs/2206.07682) in 2022, and the seed from which GPT-3 and today's assistants grew.

That November date was the end of a staged rollout. OpenAI released GPT-2 over the course of 2019, citing concerns about potential misuse: the smallest model (124M parameters) came out with the paper in February, the 355M model followed in May, and the 774M model in August. The full 1.5B model arrived last, when OpenAI reported it had seen "no strong evidence of misuse so far." It's worth being precise about what that history shows: the misuse concern wasn't about the 1.5B model alone. Every model above 124M was initially withheld, and each was released only after OpenAI had watched the previous one for abuse. The 1.5B model simply sat at the top of that ladder, and was held back the longest (nine months), as the largest and most capable model in the family.

That ladder is exactly why I'm taking my shot at the GPT-2 family. These are the models OpenAI considered capable enough to meter out one rung at a time, and they're the last generation where the flagship is small enough for one person to train: OpenAI's next flagship, GPT-3, had 175 billion parameters. Having already trained a 124M-parameter Llama-style model on a single L4, I'm planning a GPT-2 XL-level run (roughly 1–1.4B parameters) on 8 H100 GPUs. My interest is practical: **how much of that 1.5B-level performance can one person reproduce today with modern training techniques and a tightly controlled compute budget?**

Training at this scale is still *dangerous to my wallet*. After already paying for H100 time in another course project, I know how quickly a training experiment can become an expensive lesson. But with today's open tools, GPU rentals, and more efficient recipes, a **GPT-2 XL–level target** is at least something I can plan toward, test in stages, and potentially reach on my own.

The key distinction is that **model size is not model capability**. Parameter count describes how many learned weights a model has, but results also depend on the **number of tokens used in training**, the data's quality and diversity, architecture, optimization, and evaluation. A ~1.5B model trained on about 10B tokens should not be assumed to behave like a similarly sized model trained on trillions. For context, [Meta reports up to 9T pretraining tokens for Llama 3.2 1B](https://huggingface.co/meta-llama/Llama-3.2-1B)—far beyond this project's planned token budget. Research on [compute-optimal language model training](https://arxiv.org/abs/2203.15556) also shows why the balance between model size and training data matters.

Today's capable 1–2B models are about GPT-2 XL's size, but trained on roughly a thousand times more tokens than a GPT-2-level run:

| Model | Year | Parameters | Training tokens | Tokens per parameter | Training cost |
| --- | --- | ---: | ---: | ---: | ---: |
| GPT-2 XL (OpenAI) | 2019 | 1.5B | not published | — | ~USD 43,000 ([estimate](https://github.com/karpathy/nanochat)) |
| GPT-2 XL reproduction, [llm.c](https://github.com/karpathy/llm.c/discussions/677) | 2024 | 1.6B | 32B | ~20 | USD 672 |
| [nanochat](https://github.com/karpathy/nanochat), GPT-2 XL-level | 2026 | ~1–1.4B | ~7–15B | ~8–10.5 | ~USD 48 (2 h on 8×H100 at USD 3/GPU-hour) |
| **This project, Track 3 (planned, paused)** | 2026–27 | ~1–1.4B | ~8–15B | ~8–10.5 | **USD 180–290** (all phases, on Modal) |
| Llama 3.2 1B (Meta) | 2024 | 1.2B | 9T | ~7,300 | — |
| Qwen2.5-1.5B (Alibaba) | 2024 | 1.5B | 18T | ~12,000 | — |
| SmolLM2-1.7B (Hugging Face) | 2025 | 1.7B | 11T | ~6,500 | ~USD 250,000 |

Token counts for Qwen2.5 and SmolLM2, and SmolLM2's cost, are from the [SmolLM2 paper](https://arxiv.org/abs/2502.02737); Llama 3.2's is from Meta's model card. The gap to the bottom rows is mostly training data and compute, not the architecture.

So I am **not claiming that reaching ~1–1.4B parameters produces today's small-model abilities**, or that matching one benchmark recreates GPT-2 XL in every respect. The project will report **parameters, training tokens, evaluation results, and actual compute spending** together.

## Why the modern recipe, not a classic GPT-2 XL reproduction

| | Classic GPT-2 XL | Modern recipe (this plan) |
| --- | --- | --- |
| Recipe | Track 2's Llama + AdamW, scaled to 48 layers | nanochat-style: Muon for the weight matrices, modern block details, a depth-driven configuration |
| Tokens | ~30B (20 per parameter) | ~8–15B (8–10.5 per parameter) |
| Reference | llm.c: 32B tokens, 24 h on 8×H100, USD 672 at the rental price it used | nanochat: GPT-2 XL's CORE in 1.65–3 h on 8×H100, about USD 48 at USD 3 per GPU-hour |
| Our estimate on Modal | USD 1,000–1,400 per attempt | **USD 100–200 per attempt** (our own code will be slower than nanochat's) |
| End result | A base model at GPT-2 XL level | A base model at GPT-2 XL level, then SFT into a chat model |

Both teach multi-GPU training, a larger data pipeline and the operations of a long run. The modern recipe also teaches the optimizer and architecture changes behind recent small-model progress, and it fits a budget that can be saved up for in weeks rather than months. The classic estimate is based on llm.c's measured GPT-2 1.5B run, in the table above.

**Set expectations.** At this scale, "GPT-2 XL capability" means fluent paragraphs and some general knowledge, not reasoning. nanochat describes its GPT-2-grade chat model as a bit like talking to a kindergartener. The 1.5B-class models that feel capable today were trained on trillions of tokens.

## Recipe

[nanochat](https://github.com/karpathy/nanochat) (MIT) is the reference for the recipe and the numbers. **We write our own implementation**, one piece at a time, and use nanochat to check our choices and results, not as a dependency.

| Part | Plan | Notes |
| --- | --- | --- |
| Size | One depth dial sets width, heads and the training horizon. Target depth 24–26 | GPT-2 capability arrives around depth 24–26 in nanochat. That's about 1.0–1.4B parameters, depending on details such as value embeddings |
| Blocks | RoPE, RMSNorm with QK-norm, ReLU² MLP, no biases, untied embeddings, logit soft-capping | The parts nanochat combines. We add them one at a time, each with a test |
| Optimizer | Muon for the 2-D weight matrices, AdamW for embeddings and scalars | Learning rates scale with depth and width, as in nanochat |
| Precision | bf16 compute with FP32 master weights; fp8 later, if the pilot shows it pays | nanochat's leaderboard used fp8 for part of its gain |
| Context and batch | 2,048 tokens, about 0.5–1M tokens per step | nanochat moved from 0.5M to 1M tokens per step |
| Tokenizer | A new 32,768-entry BPE, with chat special tokens reserved from the start | Track 2's 32,000-entry tokenizer has no chat tokens, and adding them later means resizing the embeddings |
| Data | FineWeb-Edu `sample/100BT`, about 15B tokens (≈30 GB as `uint16`) | Keeps continuity with Track 2. nanochat later switched to NVIDIA ClimbMix, which reached GPT-2 sooner; we can test that in the rehearsal |
| Evaluation | CORE (the DCLM suite, GPT-2 XL = 0.2565), validation bits per byte, HellaSwag | Bits per byte doesn't depend on the tokenizer, so it also compares with Track 2 |
| Chat | SFT on conversation data such as SmolTalk, with the loss only on assistant tokens. DPO, or RL on GSM8K, optional | Chat evaluation: ARC, MMLU, GSM8K |

## Phases, gates and spending caps

Each phase has a spending cap and a gate: the next phase starts only when the gate is met. Phases 1–4 together cap at **USD 60**, spent before committing to the full run.

| Phase | What | Where | Gate to move on | Cap (USD) |
| --- | --- | --- | --- | ---: |
| 0. Setup | Modal workspace, budget alerts, Volume, image | Modal | Budget limit set below the next phase's cap | 0 |
| 1. Data | Train the tokenizer; tokenize about 15B tokens into the Volume with a manifest and checksums | Modal CPUs | Manifest checks pass; token count and bytes per token recorded | 10 |
| 2. Trainer | Model, Muon + AdamW, DDP, a deterministic data loader sharded by rank, resumable checkpoints, the spike guard, CORE and bits-per-byte evaluation | Codespaces, CPU tests, Colab | Tests pass. Two CPU processes (DDP with the gloo backend) give the same losses as one process with gradient accumulation. A small model trains on Colab | 0 |
| 3. Pilot | 8×H100: a 10-minute smoke run at depth 12, then about 200 steps at the target depth; save and resume across function calls | Modal | Measured tokens/s, MFU and memory; the projected full-run cost fits the Phase 5 cap | 30 |
| 4. Rehearsal | A complete run at depth 12, the whole schedule, ending with its CORE score | Modal 8×H100 | Loss curve and CORE in line with nanochat's small models; the schedule and learning rates behave as planned | 20 |
| 5. Full run | Depth 24–26 to CORE ≥ 0.2565 | Modal 8×H100 | — | Set from the pilot; expected 100–200 |
| 6. Chat | A few minutes of the SFT and DPO code on a tiny model; then SFT (and optionally DPO or RL), chat evaluation, FP16 export; chat on Colab | Colab, then Modal, then Colab | The tiny-model run's loss falls and only assistant tokens count in the SFT loss, before renting the node | 20 |

**Expected total: about USD 180–290**, of which up to USD 60 is spent on phases 1–4 before committing to the full run. Modal's Starter plan includes USD 30 of compute credits each month, which covers a phase like the data work in one month. Spreading the early phases over a few months lets the credits pay for much of them.

If a gate fails, fix the problem and repeat the phase, or shrink the plan: a smaller depth, fewer tokens, or fp8. Don't start Phase 5 on hope.

## Cost model

- **8×H100 node.** USD 3.95 per H100-hour × 8 = USD 31.60/h for the GPUs. CPU cores and memory are billed on top, about USD 2–4/h for a training container. **Plan with about USD 35 per node-hour.**
- **Full run.** nanochat reaches GPT-2 XL's CORE in 1.65–3 h on 8×H100. Allowing for our code being slower, plan **3–6 h, so USD 100–200**. The pilot replaces this estimate with the measured cost per billion tokens.
- **Checkpoints.** A 1–1.4B-parameter model with FP32 master weights and optimizer state takes roughly 11–17 GB per checkpoint. Keep one rolling checkpoint plus milestone copies. The first 1 TiB of Volume storage each month is included.
- **Time limits.** One Modal function call runs at most 24 hours, so training is resumable by design: retries restart from the last checkpoint. A stall guard stops a job that has stopped making progress.
- **GPU type.** Modal may upgrade `H100` to `H200` at no extra cost. Benchmarks in the pilot pin the type (`H100!`) so measurements are comparable.

Check [Modal pricing](https://modal.com/pricing) before each phase; the numbers above are from November 2026.

## Course work and adaptations

| Course material | Where it shows up |
| --- | --- |
| Stanford CS336 A1, Basics | Tokenizer training, the decoder-only Transformer, the training loop (Tracks 1–3) |
| Stanford CS336 A2, Systems | Track 3: DDP across 8 GPUs, sharded optimizer state, profiling, MFU and memory measurement |
| Stanford CS336 A3–A4, Scaling and data | Track 3: the depth dial and tokens-per-parameter choice, the data pipeline and its manifest |
| Stanford CS336 A5, Alignment | Track 3 Phase 6: SFT, and optionally RL on GSM8K |
| CMU 11-711, Build Your Own Llama | Llama blocks, sampling, SST-5 fine-tuning by zero-shot prompting, LoRA and full fine-tuning (Track 2's models, on Colab; [plan](SST5-Plan.md)) |

[Stanford CS336](https://cs336.stanford.edu/) · [nanochat](https://github.com/karpathy/nanochat) · [llm.c GPT-2 1.5B](https://github.com/karpathy/llm.c/discussions/677) · [Runbook](Runbook.md) · [Learning progress](Learning-Progress.md) · [Modal journal](cloud-walker-Modal.md)
