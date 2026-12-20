# Track 3 research notes

Outside work that could change the [Track 3 plan](Plan.md). The notes started while Track 3 was paused for cost. It restarted on December 19, 2026, for a reason unrelated to these notes (see the [plan](Plan.md)), and the proposals below were decided that day. **How they turned out** (Track 3 finished on December 20): ClimbMix was the pretraining data and the run reached CORE 0.2584; the head-gate A/B was dropped before the full run, so the gate was never tested at scale; the three engineering gates were used, and the pilot's throughput check is what confirmed the run's cost before it started ([learning log](Learning-Progress.md)). Each entry records what the source did, what it measured, and what it would mean for the plan.

**Ground rules for these notes**

- **The budget is fixed.** The plan's hard limit is USD 300 across gated phases, with USD 75 for phases 1–4 (it was USD 180–290 and USD 60 while Track 3 was paused). A finding counts only if it fits inside that budget or lowers the cost.
- **Proposals, then decisions.** Changes are listed as proposals. They go into `Plan.md` only once decided, in one pull request with a learning-log entry. New entries after December 19 follow the same rule.
- **Check against nanochat.** The plan's recipe and cost estimates come from [nanochat](https://github.com/karpathy/nanochat). So each outside result is compared with nanochat's own measurements before it is proposed, and a disagreement between the two is recorded rather than settled by picking one.
- **Mark who measured what.** Numbers a project reports about itself are labelled as self-reported.

## Proposals and decisions

| Area | Proposal | Why | Decision, December 19, 2026 | Source |
| --- | --- | --- | --- | --- |
| Data | Make NVIDIA ClimbMix the default pretraining data instead of FineWeb-Edu `sample/100BT`, and record FineWeb-Edu as the fallback | nanochat's largest single speed-up, and ApexLM built its mix around it. It also lowers the full-run estimate | **Accepted.** One cost found while deciding: NVIDIA licenses ClimbMix CC BY-NC 4.0, so Track 3's weights will be released under that licence ([plan](Plan.md#data-licence)) | [ApexLM](#entry-1-apexlm-gemini-4-neon-pretrainbench-december-2026) · [nanochat](#apexlm-next-to-nanochat-and-the-plan) |
| Architecture | One optional A/B test: a learned gate on each attention head's output | ApexLM measured a small gain at under 0.02% extra parameters. nanochat has no such gate | **Accepted,** tested in the Phase 4 rehearsal: two depth-12 runs, gate off and on, at equal cost | [ApexLM](#entry-1-apexlm-gemini-4-neon-pretrainbench-december-2026) |
| Method | Compare variants at equal time or cost, and only after the learning-rate decay | Both ApexLM and nanochat had results that reversed after the decay or at equal wall-clock time | **Accepted** | [ApexLM](#entry-1-apexlm-gemini-4-neon-pretrainbench-december-2026) |
| Tests and gates | Add a causality test, a throughput check against recompiles, and atomic checkpoint writes to the Phase 2 and 3 gates | Three of ApexLM's bugs would each have cost money on an 8×H100 node | **Accepted** | [Engineering lessons](#engineering-lessons-for-phases-2-and-3) |
| Leave out | MoE, multi-token prediction, two cooldown branches averaged together, 8k context, document-masked attention | Either measured negative at GPT-2 scale by nanochat, or too costly for this budget | **Unchanged:** none of these is in the plan | [Table below](#apexlm-next-to-nanochat-and-the-plan) |

## Entry 1: ApexLM (Gemini 4 Neon, PreTrainBench), December 2026

### What it is

[PreTrainBench](https://pretrainbench.org/) gives an AI agent 16 H100 GPUs, 24 hours and internet access, and asks it to pretrain the best base model it can from scratch. The agent picks the model size, architecture and data. A judge model reads each run's full transcript for rule violations. Scores come from private held-out text and an average over 22 few-shot benchmarks in language, knowledge, math and code ([launch coverage](https://digg.com/ai/t80i6s55)).

ApexLM is the name Gemini 4 Neon gave to the model it built in run `1123-192759-70e0` (continued as `1124-194544-4e4b`). The agent published its weights ([model card](https://huggingface.co/naive-labs/gemini-4-neon-seed2-1123-192759-70e0)) and a [write-up](https://pretrainbench.org/papers/1123-192759-70e0/), and its full transcripts are in the `PreTrainBench/new-traces` dataset on Hugging Face. **All numbers below are the agent's own measurements**, except the test bits per byte (BPB) of 0.730 and the few-shot score of 36.3, which the benchmark measured.

On the launch leaderboard, each agent's score averages three runs. Gemini 4 Neon led at **35.6 ± 0.8**, ahead of GPT-6.2 Astra at 34.7 ± 0.2 and Claude Opus 5.5 at 31.8 ± 0.7. For reference, human-built public models scored 55.6 (Olmicro 1.4B) and 26.2 (Pythia 1.4B) ([launch coverage](https://digg.com/ai/t80i6s55)).

### Scale and cost

| | ApexLM | Track 3 plan |
| --- | --- | --- |
| Hardware | 16×H100 (2 nodes) | 8×H100 (1 node) |
| Model | MoE, 5.38B total, 1.06B active (without embeddings) | Dense, ~1–1.4B |
| Tokens | 27.84B in Stage 1, then a 6.65B cooldown (34.49B along the final path) | ~8–15B |
| GPU time | 352 GPU-hours for the whole session. The three training stages alone took 17 h 40 min × 16 GPUs ≈ 283 GPU-hours | 3–6 node-hours for the full run, 24–48 GPU-hours |
| At Modal's USD 3.95 per H100-hour (GPU only) | ≈ USD 1,390 for the session, ≈ USD 1,120 for the training stages | USD 100–200 for the full run, with CPU and memory included |

ApexLM used about 6–12 times the GPU time of the planned full run. Repeating it is not an option inside the budget. What can transfer is the parts of its recipe and the lessons from its experiments.

### Recipe

| Part | ApexLM |
| --- | --- |
| Data | 66.5B unique tokens from 11 sources. Stage 1 mix: ClimbMix 30%, FineWeb 18%, FinePDFs 12%, code 11%, FineWeb-Edu 10%, multilingual 8%, math/arXiv 7%, Wikipedia 4%. The cooldown mixes moved weight toward Dolmino's high-quality subsets and long documents |
| Tokenizer | Byte-level BPE, 65,536 entries, chosen over 32,768 for 6.6% more bytes per token (13.5% more on multilingual text) |
| Blocks | 24 layers, width 2,048, 16 query and 4 KV heads, pre-RMSNorm, QK-norm, RoPE, ReLU² MLPs, untied embeddings |
| Additions | Value residual (layer 0's values blended into every later layer, with a learned weight per KV head). A gate on each attention head's output |
| MoE | Layer 0 dense. Layers 1–23 each have 32 routed experts with 4 picked per token, plus one shared expert, balanced with DeepSeek-V3's bias method |
| Optimizer | Muon (Newton-Schulz, 5 steps) for hidden 2-D matrices, AdamW for embeddings, output head, routers and norms. Weight decay 0.1 |
| Schedule | 400-step warmup, then a constant learning rate (Muon 2.5e-3, Adam 1e-3) for Stage 1, then a cosine decay to 0 in the cooldown |
| Batch and context | 2.1M tokens at 4,096 context in Stage 1. 4.2M tokens at 8,192 context in the cooldown, with RoPE theta raised from 50k to 500k |
| Finish | Two cooldown branches from the same checkpoint (6.65B and 2.55B tokens), averaged 80/20 |
| Systems | BF16 with FP32 master weights. FP8 tested and rejected (+2.5% speed). Data parallel over 16 GPUs with ZeRO-1, no activation checkpointing. About 266 TFLOP/s per GPU |

### What its experiments found

Neon ran about 25 small experiments before the main run, on 4 or 8 H100s, mostly comparing variants given the same training time:

- **Optimizer** (197M dense model, 1.05B tokens): Muon beat AdamW. The Polar Express and NorMuon variants of Muon led midway but lost to plain Newton-Schulz after the decay. A learning rate of 3e-3 beat 6e-3.
- **Architecture:**
  - Value residual helped, most of all on code.
  - ReLU² beat SwiGLU at equal parameter count and ran 4–11% faster.
  - A gate on each value element was worse than no gate. A gate per head gave a small gain (0.0094 lower loss at step 500).
  - Multi-token prediction had the best loss per token, but ran 21% slower and was worse at equal time.
- **Dense vs MoE** (22 minutes on 8×H100 each): 32 experts with 4 active (616M total, 132M active) beat a 204M dense model, 1.0510 BPB to 1.0590. 64 experts with 6 active didn't see enough tokens to train well and lost.
- **Data:** a balanced mix over 8 domains, anchored on ClimbMix, gave the best BPB. FineWeb plus FineWeb-Edu was worst.
- **Finish:** the 80/20 average of the two cooldowns beat each branch on every held-out domain (0.7472 BPB, against 0.7495 for the main branch alone).

**Results.** HellaSwag 60.46%, PIQA 77.42%, ARC-Easy 67.17%, ARC-Challenge 38.14%, MMLU 26.69%, GSM8K 15.39% (4-shot). No post-training was run. The write-up attributes the near-chance MMLU to too few training tokens for the model's size.

### ApexLM next to nanochat and the plan

| Item | ApexLM found | nanochat found ([log](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/dev/LOG.md)) | For Track 3 |
| --- | --- | --- | --- |
| **Data** | Built its mix around ClimbMix. Its 8-domain mix beat ClimbMix alone on BPB, but that BPB was measured on its own held-out set, which covers the same 8 domains. The write-up gives MMLU for that mix, not a benchmark average | Switching from FineWeb-Edu to ClimbMix was nanochat's largest single gain: time to GPT-2 fell from 2 h 46 min to 2 h 1 min (27%), and the model shrank from depth 26 to 24. Five earlier attempts to beat FineWeb-Edu (FineWeb, a FinePDFs/DCLM/FineWeb-Edu mix, Olmo's mix, DCLM) lost on CORE | **Proposed: ClimbMix as the default.** Plan.md already names it as a possible rehearsal test. Two independent projects now point the same way. Cost: Track 2 BPB comparisons no longer line up, because the data differs |
| **Tokenizer** | 65k chosen over 32k. In a 20-minute test it raised the benchmark average from 40.63% to 41.21% | Uses 32,768 | **Keep 32,768.** One short test is weak evidence. A larger vocabulary also doubles nanochat's value-embedding tables, which are vocabulary-sized |
| **Value residual** | Layer 0's values blended into each later layer | Already has a form of it: value embeddings added to V on alternating layers, with a gate per KV head | **Already covered** by the nanochat-style blocks |
| **Head gate** | Small gain at step 500, under 0.02% extra parameters | Not in nanochat | **Optional test**, at small scale on Colab before any paid phase. Judge it after the decay. *Decided December 19: tested in the Phase 4 rehearsal on Modal instead* |
| **Residual scalars** (x0/resid lambdas) | Small gain, dropped for a 6% memory-bandwidth cost | Kept | **Keep nanochat's**, measured at the target scale |
| **ReLU² over SwiGLU** | ReLU² better | ReLU² better at depths 12 and 24 | **Already in the plan** |
| **Multi-token prediction** | Worse at equal time | Worse in wall-clock time | **Leave out** |
| **MoE** | Beat dense at equal time, at 16-GPU scale | Better per step, but slower in wall-clock time at GPT-2 scale. PyTorch's grouped matmul doesn't support FP8 | **Leave out.** Measured negative at this target, and it conflicts with FP8 |
| **Optimizer** | Plain Newton-Schulz beat Polar Express after the decay | Uses Polar Express | **Keep nanochat's.** The lesson to carry: rank variants only after the decay |
| **FP8** | +2.5%, rejected | Used in the leaderboard runs | **Unchanged:** the pilot measures it, as the plan says |
| **Schedule** | Constant learning rate, then cosine decay over the last ~20% | Linear decay over the last 65% of steps | **Keep nanochat's** schedule, tuned for this target |
| **Averaging two cooldowns** | +0.0023 BPB over the main branch | Weight averaging (EMA/SWA) tried and didn't help | **Leave out.** nanochat decays over the last 65% of steps, so a second branch would cost about two-thirds of another run |
| **8k context in cooldown** | Used for long documents | 2,048 context | **Leave out.** The CORE tasks are short |
| **Document-masked attention** | Used | ~0.0002 BPB, called noise, not merged | **Leave out** |

### What ClimbMix would do to the cost

The plan's full-run estimate was 3–6 node-hours at about USD 35/h, so USD 100–200. If our trainer gained the same 27% that nanochat did, that would be about 2.2–4.4 hours, roughly **USD 75–155**. (With Modal's December 19 price of USD 4.29 per H100-hour, about USD 38 per node-hour, the same hours cost USD 85–170, the figure now in the plan.) That is an assumption, not a measurement: the pilot and rehearsal would replace it. nanochat also needed only about 150 data shards (~7B tokens) for GPT-2 capability on ClimbMix, which would make Phase 1's tokenization smaller.

### Engineering lessons for phases 2 and 3

| ApexLM bug | Effect | Where it goes in the plan |
| --- | --- | --- |
| `torch.compile` recompiled on a `self.layer_idx == 0` check | Throughput fell from ~265 to 91 TFLOP/s per GPU | Phase 3 pilot gate: compare steady throughput with the expected number before the long run |
| `index_add_` plus an unstable sort | A tiny leak of future tokens into the past | Phase 2 tests: a causality test (changing later tokens must not change earlier outputs). The first Modal code had one ([learning log](Learning-Progress.md), November 13), deleted with that code, so it is written again |
| Non-atomic writes on a shared volume | Readers could see half-written files | Phase 2 checkpoints: write to a temporary name, then rename, before the Modal Volume commit |
| Meta-device initialization in transformers 5 | NaN RoPE buffers on load | Phase 6 export: load the exported model and compare its outputs with the training model's |

### What this entry doesn't change

The reason for the pause, at the time this entry was written. ApexLM spent about 283 GPU-hours on its training stages and still came out with near-chance MMLU and no chat ability. Even with ClimbMix's saving, Track 3 would still produce a ~1–1.4B model far weaker than open models of its size. The proposals above make a restarted Track 3 cheaper and better informed. They don't make the run more worth its cost.

## Entry template

Add new entries above this template.

- **What it is** — The source, who made it, the date, and links. Which numbers are self-reported.
- **Scale and cost** — Hardware, tokens, GPU time, and a cost at Modal's current price, next to the plan's.
- **What it found** — The results relevant to Track 3, with the comparison they were measured under (same tokens, same time, same cost).
- **Against nanochat and the plan** — Agreement, disagreement, and what is already covered.
- **Proposals** — Add any to the summary table at the top. Mark what is an estimate.

## Sources

[ApexLM write-up](https://pretrainbench.org/papers/1123-192759-70e0/) · [ApexLM model card](https://huggingface.co/naive-labs/gemini-4-neon-seed2-1123-192759-70e0) · [PreTrainBench](https://pretrainbench.org/) · [launch coverage and leaderboard](https://digg.com/ai/t80i6s55) · nanochat at commit `92d63d4`: [experiment log](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/dev/LOG.md), [leaderboard](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/dev/LEADERBOARD.md), [model code](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/gpt.py) · [Modal pricing](https://modal.com/pricing) · [Track 3 plan](Plan.md)
