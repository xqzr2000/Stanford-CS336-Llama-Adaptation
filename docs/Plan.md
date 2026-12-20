# Project plan: a GPT-2 XL-class model on Modal

Train a GPT-2 XL-class language model from random weights on one Modal 8×H100 node, then fine-tune it into a small chat model. The target is **GPT-2 XL's capability, not its exact recipe**: a DCLM CORE score of at least **0.2565**, the score of OpenAI's 1.5B GPT-2, reached with a modern training recipe for a small fraction of the classic cost.

This is Track 3. Tracks 1 and 2 (TinyStories and the 124M FineWeb-Edu model) run on Colab, and so does SST-5 fine-tuning of the 124M model ([plan](SST5-Plan.md)). Post-training happens only here, in Phase 6: small-scale SFT and DPO on the 124M model were dropped on December 4, 2026, because what they would teach is mostly specific to that model.

**Status: completed on December 20, 2026.** Pretraining reached **CORE 0.2584** against the 0.2565 target (one run, inside the 0.251–0.268 spread of nanochat's), and the chat models are released on Hugging Face: the SFT model of record ([`Llama-CS336-Track3-1.4B-SFT`](https://huggingface.co/xqzr200/Llama-CS336-Track3-1.4B-SFT), ChatCORE 0.2096) and its DPO version (0.2029). **Total: USD 156.10**, under the USD 180–265 expected. Where the work departed from this plan: only the gate-off rehearsal ran, so the head gate stayed off; the full run's first attempt was cancelled at step 342 by a launcher bug and run again; and Phase 6 went over its USD 20 cap (USD 29.46), because each SFT call compiles for about 6 minutes. The plan below is kept as it was written, with results added under [Progress](#phases-gates-and-spending-caps); the [learning log](Learning-Progress.md) has the details.

**Restarted on December 19, 2026, before any Track 3 code or paid run.** Track 3 was paused on December 6 for money and time, with its budget going to [SmolOCR](https://github.com/xqzr2000/Russells_SmolOCR). On December 18, Anthropic [announced](https://www.anthropic.com/news/expanding-safeguards-ai-research) that, starting with its next Opus model, Claude will block requests about LLM pretraining data, tokenizers, model architectures, optimizers and scaling, at all model sizes. Track 3 is exactly that work, and I build it with Claude's help, so I postponed SmolOCR and moved its money here: **USD 300 for the whole plan**, Phases 0–6, each still behind its spending cap and gate. The [README](../README.md#3-track-3-a-gpt-2-xl-level-model) and the [learning log](Learning-Progress.md) record both decisions.

The December 19 restart applied the accepted proposals from the [Track 3 research notes](Track3-Research.md): ClimbMix as the pretraining data, a per-head attention gate tested in the rehearsal (that A/B was later dropped; the gate stayed off), the fair-comparison rule, and three extra engineering gates. Because the help may stop partway, the code for every phase is written and tested before the first GPU run ([Working without Claude](#working-without-claude)).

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
| **This project, Track 3** | 2026 | 1.38B | 6.93B | 5.0 (9.5 per scaling parameter) | **USD 156.10** for all phases on Modal (USD 180–265 expected, USD 300 cap) |
| Llama 3.2 1B (Meta) | 2024 | 1.2B | 9T | ~7,300 | — |
| Qwen2.5-1.5B (Alibaba) | 2024 | 1.5B | 18T | ~12,000 | — |
| SmolLM2-1.7B (Hugging Face) | 2025 | 1.7B | 11T | ~6,500 | ~USD 250,000 |

Token counts for Qwen2.5 and SmolLM2, and SmolLM2's cost, are from the [SmolLM2 paper](https://arxiv.org/abs/2502.02737); Llama 3.2's is from Meta's model card. The gap to the bottom rows is mostly training data and compute, not the architecture.

So I am **not claiming that reaching ~1–1.4B parameters produces today's small-model abilities**, or that matching one benchmark recreates GPT-2 XL in every respect. The project reports **parameters, training tokens, evaluation results, and actual compute spending** together.

## Why the modern recipe, not a classic GPT-2 XL reproduction

| | Classic GPT-2 XL | Modern recipe (this plan) |
| --- | --- | --- |
| Recipe | Track 2's Llama + AdamW, scaled to 48 layers | nanochat-style: Muon for the weight matrices, modern block details, a depth-driven configuration |
| Tokens | ~30B (20 per parameter) | ~7–10B on ClimbMix (nanochat's ratio of about 8.7–9.5) |
| Reference | llm.c: 32B tokens, 24 h on 8×H100, USD 672 at the rental price it used | nanochat: GPT-2 XL's CORE in 1.65–2.02 h on 8×H100 on ClimbMix (2.76–3.04 h on FineWeb-Edu), about USD 40–50 at USD 3 per GPU-hour |
| Our estimate on Modal | USD 1,000–1,400 per attempt | **USD 85–170 per attempt** (our own code will be slower than nanochat's) |
| End result | A base model at GPT-2 XL level | A base model at GPT-2 XL level, then SFT into a chat model |

Both teach multi-GPU training, a larger data pipeline and the operations of a long run. The modern recipe also teaches the optimizer and architecture changes behind recent small-model progress, and it fits a budget that can be saved up for in weeks rather than months. The classic estimate is based on llm.c's measured GPT-2 1.5B run, in the table above.

**Set expectations.** At this scale, "GPT-2 XL capability" means fluent paragraphs and some general knowledge, not reasoning. nanochat describes its GPT-2-grade chat model as a bit like talking to a kindergartener. The 1.5B-class models that feel capable today were trained on trillions of tokens.

## Recipe

[nanochat](https://github.com/karpathy/nanochat) (MIT) is the reference for the recipe and the numbers. **We write our own implementation**, one piece at a time, and use nanochat to check our choices and results, not as a dependency.

| Part | Plan | Notes |
| --- | --- | --- |
| Size | One depth dial sets width, heads and the training horizon. Target depth 24 | nanochat needed depth 26 on FineWeb-Edu and depth 24 on ClimbMix to reach GPT-2's CORE. That's about 1.0–1.4B parameters, depending on details such as value embeddings |
| Blocks | RoPE, RMSNorm with QK-norm, ReLU² MLP, no biases, untied embeddings, logit soft-capping. A switch for a learned gate on each attention head's output, off by default | The parts nanochat combines. We add them one at a time, each with a test. The head gate isn't in nanochat; the Phase 4 rehearsal tests it ([research notes](Track3-Research.md)) |
| Optimizer | Muon for the 2-D weight matrices, AdamW for embeddings and scalars | Learning rates scale with depth and width, as in nanochat |
| Precision | bf16 compute with FP32 master weights; fp8 later, if the pilot shows it pays | nanochat's leaderboard used fp8 for part of its gain |
| Context and batch | 2,048 tokens, about 0.5–1M tokens per step | nanochat moved from 0.5M to 1M tokens per step |
| Tokenizer | A new 32,768-entry byte-level BPE trained on ClimbMix, with nanochat's nine special tokens reserved from the start: `<\|bos\|>`, and start and end tokens for user, assistant, python and output | Track 2's 32,000-entry tokenizer has no chat tokens, and adding them later means resizing the embeddings. Reserving nanochat's set lets Phase 6 render conversations, tool calls included, the way nanochat does. The research notes keep 32,768 over ApexLM's 65,536 |
| Data | NVIDIA ClimbMix, from `karpathy/climbmix-400b-shuffle`, nanochat's repack of [`nvidia/Nemotron-ClimbMix`](https://huggingface.co/datasets/nvidia/Nemotron-ClimbMix). 220 training shards tokenized, about 11.9B tokens (≈23.7 GB as `uint16`), plus nanochat's validation shard, `shard_06542`. Packing rows nanochat's way discards about 11% of tokens, so about 10.5B can be trained on before data repeats | nanochat's largest single speed-up: time to GPT-2 fell from 2 h 46 min to 2 h 1 min, and it needed about 7B tokens at depth 24. The extra tokens leave room for a longer run. Licensed CC BY-NC 4.0 ([Data licence](#data-licence)) |
| Evaluation | CORE (the DCLM suite, GPT-2 XL = 0.2565), validation bits per byte on ClimbMix, HellaSwag, and bits per byte on Track 2's FineWeb-Edu validation windows | Bits per byte doesn't depend on the tokenizer, but it does depend on the text. Measuring on Track 2's FineWeb-Edu windows keeps the two tracks comparable now that the training data differs |
| Chat | SFT on conversation data such as SmolTalk, with the loss only on assistant tokens. DPO, or RL on GSM8K, optional | Chat evaluation: ARC, MMLU, GSM8K |

## Data licence

NVIDIA releases ClimbMix under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) and describes it as for research and development only. nanochat's repack is tagged MIT on Hugging Face, but a repack doesn't change the terms of the data it holds, so this project follows NVIDIA's.

Whether a dataset's licence extends to the weights of a model trained on it is not settled. This project takes the cautious reading:

- **Code** stays under the repository's [MIT License](../LICENSE).
- **Track 3's model weights** are released under CC BY-NC 4.0, with ClimbMix and NVIDIA credited: the two chat models since December 20, 2026, on Hugging Face. The base model (`full-d24`) stays on the Modal Volume, not released. Tracks 1 and 2 are unchanged: their weights stay MIT, and their data licences are the ones the README lists.

The chat models add two more sources with terms of their own (checked December 20, 2026, before the release):

- **Llama 3.1 outputs in the SFT data.** smol-smoltalk (Apache 2.0) includes SmolTalk's Smol-Magpie-Ultra, generated by Llama 3.1 405B Instruct. The Llama 3.1 Community License asks that a model trained on Llama outputs and then distributed include "Llama" at the beginning of its name and say "Built with Llama". Hugging Face released its own SmolLM2 instruct models, trained on the same data, without that; this project follows the licence anyway, the same cautious reading as for ClimbMix: the models are `Llama-CS336-Track3-1.4B-SFT` and `-DPO`, and their cards carry the notice.
- **Proprietary-model outputs in the DPO data.** UltraFeedback (MIT) holds answers from 17 models, including GPT-4, GPT-3.5 Turbo and Bard, rated by GPT-4. Those providers' terms bind their own users; whether they reach a model trained on the data is unsettled. It affects only the DPO model, which is released non-commercially and for comparison.

FineWeb-Edu (ODC-By 1.0) would have avoided the restriction, at the cost of a slower and more expensive full run. That trade-off was weighed and chosen on December 19, 2026 ([learning log](Learning-Progress.md)).

## Phases, gates and spending caps

Each phase has a spending cap and a gate: the next phase starts only when the gate is met. Phases 1–4 together cap at **USD 75**, spent before committing to the full run. The whole of Track 3 has a hard limit of **USD 300**.

| Phase | What | Where | Gate to move on | Cap (USD) |
| --- | --- | --- | --- | ---: |
| 0. Setup | Modal workspace, budget alerts, Volume, image | Modal | Workspace budget limit set below the next phase's cap, and never above the USD 300 total | 0 |
| 1. Data | Train the tokenizer on ClimbMix; tokenize 220 training shards (about 11.9B tokens) and the validation shard into the Volume, with a manifest and checksums | Modal CPUs | Manifest checks pass; token count and bytes per token recorded; the special tokens encode to their reserved IDs | 10 |
| 2. Code | **All of Phases 2–6's code**, written and tested before any GPU run: model with the head-gate switch, Muon + AdamW, DDP, a deterministic data loader sharded by rank, resumable checkpoints written atomically, the spike and stall guards, CORE and bits-per-byte evaluation, and the Phase 6 SFT and DPO code | Codespaces, CPU tests, Colab | Tests pass, including a causality test (changing later tokens must not change earlier outputs) and an interrupted-write test for checkpoints. Two CPU processes (DDP with the gloo backend) give the same losses as one process with gradient accumulation. A small model trains on Colab | 0 |
| 3. Pilot | 8×H100: a 10-minute smoke run at depth 12, then about 200 steps at the target depth; save and resume across function calls | Modal | Measured tokens/s, MFU and memory; steady throughput close to the expected number, with no recompiles; the projected full-run cost fits the Phase 5 cap | 30 |
| 4. Rehearsal | Two complete runs at depth 12, the whole schedule, ending with their CORE scores: head gate off, then on, at equal cost | Modal 8×H100 | Loss curve and CORE in line with nanochat's small models; the schedule and learning rates behave as planned. The gate is kept only if it wins after the decay | 35 |
| 5. Full run | Depth 24 to CORE ≥ 0.2565 | Modal 8×H100 | — | Set from the pilot; expected 85–170 |
| 6. Chat | A few minutes of the SFT and DPO code on a tiny model; then SFT (and optionally DPO or RL), chat evaluation, FP16 export; chat on Colab | Colab, then Modal, then Colab | The tiny-model run's loss falls and only assistant tokens count in the SFT loss, before renting the node | 20 |

**Progress.** Phase 1 done on December 19, 2026: 11,851,623,260 training tokens in 220 shards (190, then 30 more as margin) and 54,051,546 validation tokens, all checks passed, USD 0.85 for the first 190 ([learning log](Learning-Progress.md)). Phase 2 is under way, in parts: the model and the optimizer match nanochat's exactly (identical outputs, and identical optimizer steps, from the same weights); the data loader, multi-process training and checkpoints are done and resume exactly; the trainer (logging, validation bits per byte, timed checkpoints, cost caps, the spike and stall guards) and the Modal launcher for Phases 3–5 are written and tested on CPUs, not yet run on GPUs; CORE evaluation is nanochat's, checked against it on all 22 tasks, and runs at the end of every rehearsal and full run. The chat model's code is done too: conversation rendering with the SFT mask, the pinned chat datasets, a KV cache and nanochat's engine with the calculator, and ChatCORE, all giving nanochat's results (part 6a); then SFT (nanochat's), DPO (ours) and the float16 export, run end to end on a tiny model (part 6b). With part 6b merged and tested, all of Phases 2–6's code exists, and the pilot (Phase 3) can start. **Phases 3–5 done on December 20, 2026:** the smoke runs and pilot passed their gates, the depth-12 rehearsal scored CORE 0.137, and the full run (depth 24, 6,612 steps) scored **CORE 0.2584** against the 0.256525 target, with 0.6998 validation bits per byte. Modal's December bill for all of Track 3 so far is USD 126.64 (USD 96.64 after the USD 30 credit), inside the Phase 1–5 caps ([learning log](Learning-Progress.md)). **Phase 6 done the same day:** SFT (validation 0.2693 bits per byte, ChatCORE 0.2096 at 500 problems per task) and DPO (preference accuracy 70.6%, ChatCORE 0.2029); the SFT model is the chat model of record. Both are released on Hugging Face under CC BY-NC 4.0, with a [chat notebook](../notebooks/Track3_Chat.ipynb). Phase 6 billed USD 29.46, over its USD 20 cap: each SFT call compiles for about 6 minutes, which the cap hadn't allowed for. **Track 3 in all: USD 156.10** (USD 126.10 after the USD 30 credit), inside the USD 300 limit and below the plan's USD 180–265 estimate.

**Expected total: about USD 180–265**, of which up to USD 75 is spent on phases 1–4 before committing to the full run. The rest of the USD 300 is a reserve, but it is not enough for a second full run. Modal's Starter plan includes USD 30 of compute credits each month, which covers the data work.

If the first rehearsal run costs more than half of Phase 4's cap, skip the gate-on run and keep the gate off. **Comparisons are fair or not made:** variants are compared at equal time or cost, and only after the learning-rate decay, because both nanochat and ApexLM had results that reversed after it ([research notes](Track3-Research.md)).

If a gate fails, fix the problem and repeat the phase, or shrink the plan: a smaller depth, fewer tokens, or fp8. Don't start Phase 5 on hope.

## Cost model

- **8×H100 node.** USD 4.29 per H100-hour × 8 = USD 34.33/h for the GPUs. CPU cores and memory are billed on top, about USD 2–4/h for a training container. **Plan with about USD 38 per node-hour.**
- **Full run.** On ClimbMix, nanochat reaches GPT-2 XL's CORE in 1.65–2.02 h on 8×H100. Allowing for our code being slower, plan **2.2–4.4 h, so USD 85–170**. The pilot replaces this estimate with the measured cost per billion tokens.
- **One run, one score.** CORE varies between identical runs. nanochat ran its ClimbMix depth-24 recipe seven times and scored 0.251–0.268, with a mean of 0.257, just above the 0.2565 target. A single run near the line can land on either side of it. The reserve doesn't pay for a second full run, so a miss is reported as a miss, with its score and loss.
- **Checkpoints.** A 1–1.4B-parameter model with FP32 master weights and optimizer state takes roughly 11–17 GB per checkpoint. Keep one rolling checkpoint plus milestone copies. The first 1 TiB of Volume storage each month is included.
- **Time limits.** One Modal function call runs at most 24 hours, so training is resumable by design: retries restart from the last checkpoint. A stall guard stops a job that has stopped making progress.
- **GPU type.** Modal may upgrade `H100` to `H200` at no extra cost. Benchmarks in the pilot pin the type (`H100!`) so measurements are comparable.

Check [Modal pricing](https://modal.com/pricing) before each phase; the numbers above were checked on December 19, 2026 (H100 at USD 0.001192 per second).

## Working without Claude

I write this project with Claude's help. From Anthropic's next Opus model, [that help will be blocked](https://www.anthropic.com/news/expanding-safeguards-ai-research) for exactly this kind of work. Anthropic hasn't given a date. In its apps, blocked requests are meant to fall back to an earlier Claude model, but the announcement doesn't say which model or for how long. So the plan assumes the help can stop partway, and makes sure that what is left can be done by me alone:

- **Code first.** Phase 1's data code is written, tested and run first, on Modal CPUs within the monthly credit, so the tokenized data is saved early. Phase 2 then writes and tests the code for every later phase, Phase 6 included, before the first GPU run, so a block can't leave the code half-written.
- **A full runbook.** Each phase's pull request fills in its [runbook](Runbook.md) section with the exact commands, the expected output, and the numbers that mean pass or fail.
- **A troubleshooting guide.** What to do for loss spikes, NaNs, running out of memory, stalls, slow throughput and failed resumes, with the place in the code where each fix goes. It arrives with the trainer's pull request.
- **A walkthrough notebook.** A Colab notebook, [`notebooks/Track3_Walkthrough.ipynb`](../notebooks/Track3_Walkthrough.ipynb), that runs each piece of Track 3 at tiny scale on a T4 and explains it: the tokenizer and data, the model, Muon, the data loader, a short training run, CORE on a few tasks, and SFT. It replaces the markdown code walkthrough planned on December 19. Each phase's pull request adds its section, so the notebook always matches the code that exists.

### How the code is organised

- **One package.** All Track 3 code lives once, in the `track3/` Python package, with its tests in `tests/`. The Modal jobs and the notebook both import it, so the notebook runs exactly the code Modal runs. Tracks 1 and 2 kept their code inside their notebooks; Track 3 can't, because it runs as ordinary Python files across 8 GPUs.
- **One pull request per phase.** Claude writes each phase's code, tests, notebook section and runbook section. I review the pull request, run the notebook section on Colab, and ask about anything unclear before merging.

## After Track 3: SmolOCR

Track 3 wasn't planned as the first half of anything, but it makes one. After pretraining a ~1B model from random weights here, the next step is [SmolOCR](https://github.com/xqzr2000/Russells_SmolOCR): adapting a pretrained model of about the same size, SmolLM2-1.7B, into a document-OCR model. Track 3 is done, so SmolOCR is next; none of its work happens in this repository.

## Course work and adaptations

| Course material | Where it shows up |
| --- | --- |
| Stanford CS336 A1, Basics | Tokenizer training, the decoder-only Transformer, the training loop (Tracks 1–3) |
| Stanford CS336 A2, Systems | Track 3: DDP across 8 GPUs, sharded optimizer state, profiling, MFU and memory measurement |
| Stanford CS336 A3–A4, Scaling and data | Track 3: the depth dial and tokens-per-parameter choice, the data pipeline and its manifest |
| Stanford CS336 A5, Alignment | Track 3 Phase 6: SFT, and optionally RL on GSM8K |
| CMU 11-711, Build Your Own Llama | Llama blocks, sampling, SST-5 fine-tuning by zero-shot prompting, LoRA and full fine-tuning (Track 2's models, on Colab; [plan](SST5-Plan.md)) |

[Stanford CS336](https://cs336.stanford.edu/) · [nanochat](https://github.com/karpathy/nanochat) · [llm.c GPT-2 1.5B](https://github.com/karpathy/llm.c/discussions/677) · [Runbook](Runbook.md) · [Learning progress](Learning-Progress.md) · [Modal journal](cloud-walker-Modal.md)
