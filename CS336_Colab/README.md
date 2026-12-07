# CS336 Colab

The Colab side of the project: two language models trained from random weights in Google Colab notebooks, each with its saved outputs, metrics and plots.

| Track | Folder | Model | Status |
| --- | --- | --- | --- |
| [TinyStories](#tinystories) | [`TinyStories/`](TinyStories/) | 22.7M-parameter Transformer, Stanford CS336 Assignment 1, on a T4 | **Done.** 327.68M tokens, full-split validation loss **1.4099** |
| [FineWeb-Edu](#fineweb-edu) | [`FineWebEdu/`](FineWebEdu/) | 124.7M-parameter Llama, CMU 11-711 blocks at GPT-2 Small size, bf16 on an L4 | **Done.** 10.0B tokens, full-split validation loss **2.984**, HellaSwag **31.19%** (GPT-2 124M: 29.65%) · model releases: [final](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/releases/tag/fineweb-edu-124m-v1), [Stage 1](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/releases/tag/fineweb-edu-124m-stage1-v1) |

```text
CS336_Colab/
├── README.md
│
├── TinyStories/
│   ├── CS336_TinyStories_Training.ipynb          # Original training notebook
│   ├── CS336_TinyStories_Trained.ipynb           # Trained notebook, saved outputs & story generator
│   └── runs/
│       ├── metrics.json
│       └── learning_curves.png
│
└── FineWebEdu/
    ├── CS336_FineWebEdu_Llama124M_LR_Sweep.ipynb         # Token cache, smoke test, probe & LR sweep
    ├── CS336_FineWebEdu_Llama124M_Trained_Stage_1.ipynb  # Full training, Stage 1 results
    ├── CS336_FineWebEdu_Llama124M_Trained_Stage_2.ipynb  # Full training, Stage 2 results
    ├── CS336_FineWebEdu_Llama124M_Inference_Comparison.ipynb  # Six checkpoints and GPT-2 124M, side by side
    ├── CS336_FineWebEdu_Llama124M_SST5_Finetuning.ipynb       # SST-5 fine-tuning, clean: run it yourself
    ├── CS336_FineWebEdu_Llama124M_SST5_Finetuned.ipynb        # SST-5 fine-tuning, the full run with outputs
    └── runs/
        ├── lr_sweep_v1/
        │   ├── sweep_summary.json
        │   └── lr_sweep.png
        │
        └── full_v1/
            ├── run_config.json
            ├── probe-l4.json
            ├── token_cache_manifest.json
            │
            ├── stage1_2.5B/
            │   ├── main_metrics.json
            │   ├── branch_metrics.json
            │   ├── model.json
            │   └── training_curves.png
            │
            ├── stage2_10B/
            │   ├── main_metrics.json            # The whole main run, steps 0–19,073
            │   ├── model.json                   # The final model card
            │   ├── summary.json
            │   └── training_curves.png
            │
            ├── inference/
            │   ├── summary.csv                  # One row per model: losses, HellaSwag, probes, repetition
            │   ├── results.json                 # Everything measured, including every completion
            │   └── progress.png                 # The measures against training tokens
            │
            └── sst5/
                ├── summary.csv                  # One row per model and method: chosen setting, dev and test accuracy
                ├── results.json                 # Every run: settings, dev accuracy per epoch, confusion matrices
                ├── timing.json                  # One T4 epoch in fp32 and in fp16
                ├── classifier.json              # Model card of the released classifier
                ├── accuracy.png
                └── confusion.png
```

## TinyStories

This track follows Stanford CS336 Assignment 1. We trained a byte-level BPE tokenizer and a 22.7M-parameter Transformer from random weights on TinyStories using a Google Colab T4.

- [Trained notebook with saved outputs](TinyStories/CS336_TinyStories_Trained.ipynb) · [Open in Colab](https://colab.research.google.com/github/xqzr2000/Stanford-CS336-Llama-Adaptation/blob/main/CS336_Colab/TinyStories/CS336_TinyStories_Trained.ipynb)
- [Original training notebook](TinyStories/CS336_TinyStories_Training.ipynb)

### Training results

Each sweep run processed 40.96 million tokens. Of the five peak learning rates tested, `3e-3` gave the lowest full-split validation loss. We used that rate for a fresh full-budget run.

| Run | Peak LR | Tokens processed | Sampled validation loss | Full-split validation loss |
| --- | ---: | ---: | ---: | ---: |
| 40M sweep | `3e-4` | 40.96M | 1.9418 | 1.8831 |
| 40M sweep | `1e-3` | 40.96M | 1.7303 | 1.6774 |
| 40M sweep | `3e-3` | 40.96M | 1.7035 | 1.6544 |
| 40M sweep | `5e-3` | 40.96M | 1.8117 | 1.7569 |
| 40M sweep | `7e-3` | 40.96M | 1.8797 | 1.8271 |
| Full run | `3e-3` | **327.68M** | **1.4466** | **1.4099** |

The full run finished 40,000 optimizer steps with a full-split perplexity of **4.10**. The orange line in the plot shows cross-entropy on the same 512 held-out windows at each evaluation. It ends just below the CS336 handout's 1.45 reference. The full-split score comes from a separate evaluation at the end of training.

![Training and sampled validation loss over 327.68 million tokens](TinyStories/runs/learning_curves.png)

The [run metrics](TinyStories/runs/metrics.json) include the configuration and complete loss history. [Download `model.pt`](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/releases/download/tinystories-v1/model.pt) from the [`tinystories-v1` release](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/releases/tag/tinystories-v1).

### What changed in the generated stories

Both models continued the same prompt about a little robot finding a blue kite at the same peak learning rate of `3e-3`. The sweep sample repeats itself and drifts through a bird, a balloon, and an unexplained angel. The full-run sample keeps the robot and the girl at the center of the story and follows a clear sequence where she loses her kite, the robot retrieves it from a tree, and they become friends. It still has a local continuity slip when the robot takes a kite before going to look for it.

See Section 12 of the [trained notebook](TinyStories/CS336_TinyStories_Trained.ipynb) for both stories and the side-by-side analysis. The comparison uses the 40.96M-token sweep checkpoint and the 327.68M-token full-run checkpoint.

### Model and training settings

| Setting | Value |
| --- | --- |
| Architecture | Pre-norm decoder with RMSNorm, RoPE, causal multi-head attention, and SwiGLU |
| Size | 22,696,448 parameters, 4 layers, width 512, 16 heads, feed-forward width 1,344, untied embeddings |
| Tokenizer | 10,000-entry byte-level BPE trained on the TinyStoriesV2-GPT4 training split |
| Context and batch | 256 tokens, 32 sequences per optimizer step |
| Optimizer | AdamW with β = (0.9, 0.95), weight decay 0.1, and gradient clipping at 1.0 |
| Schedule | 5% linear warmup, then cosine decay to 10% of the peak learning rate |
| T4 precision | FP16 autocast with gradient scaling, with FP32 training weights and optimizer state |

The notebook includes a hand-written attention implementation. `FAST_ATTENTION = True` uses PyTorch's fused attention for training, and the notebook checks that both implementations produce the same output.

### Generate stories in Colab

1. [Open the trained notebook in Colab](https://colab.research.google.com/github/xqzr2000/Stanford-CS336-Llama-Adaptation/blob/main/CS336_Colab/TinyStories/CS336_TinyStories_Trained.ipynb). A CPU runtime is enough.
2. In Section 1, set `MODE = "generate"` and `GENERATE_FROM = "github"`.
3. Select **Runtime → Run all**. Section 10 downloads the released weights and prints a story. This mode skips Drive mounting, data preparation, and training.
4. Change `PROMPT` in Section 10 and rerun that cell to try your own opening.

To use a manually downloaded copy, upload it through Colab's Files sidebar and set `GENERATE_FROM = "local"` and `LOCAL_MODEL_PATH = Path("/content/model.pt")`, adjusting the path to match your upload.

If you have the export in Drive at `MyDrive/CS336_TinyStories/runs/full-lr3e-03/model.pt`, use `MODE = "generate"`, `GENERATE_FROM = "drive"`, `PROFILE = "full"`, and `PEAK_LR = 3e-3`.

### Reproduce the full run on a T4

1. Open the trained notebook in Colab and select **Runtime → Change runtime type → T4 GPU**.
2. Use `MODE = "train"`, `PROFILE = "full"`, and `PEAK_LR = 3e-3`. Run from the top and mount Drive when prompted. The first session prepares the tokenizer and token files, which later sessions reuse.
3. After a disconnect, run from the top again with the same settings. The training loop saves a checkpoint about once an hour and keeps the newest two. It tries the older checkpoint if the newest one is unreadable.

The final model export contains FP16 weights, the architecture configuration, the tokenizer, and validation results. Resuming training requires the Drive checkpoints, which also store the optimizer and training state.

The run writes its checkpoints, export, metrics, and plot to `MyDrive/CS336_TinyStories/runs/full-lr3e-03/`. The shared tokenizer and encoded splits live under `MyDrive/CS336_TinyStories/data/`. Allow about 3 GB of free Drive space.

## FineWeb-Edu

This track trains the 124,668,672-parameter Llama of [Track 2](../README.md#2-practicing-at-124m-a-llama-style-model-on-fineweb-edu) from random weights on [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) `sample/10BT`. It uses CMU 11-711 Llama 2 blocks at GPT-2 Small's depth and width, a 32,000-entry BPE tokenizer trained on FineWeb-Edu, and bf16 on a Colab L4. It runs in four notebooks:

- [LR sweep notebook](FineWebEdu/CS336_FineWebEdu_Llama124M_LR_Sweep.ipynb): builds the first token cache, runs the smoke test and probe, and sweeps the peak learning rate.
- [Stage 1 trained notebook](FineWebEdu/CS336_FineWebEdu_Llama124M_Trained_Stage_1.ipynb): the full-training notebook with its saved output up to the end of Stage 1. It also explains the compute math (parameters, tokens, FLOPs, MFU) and the warmup–stable–decay schedule, with this run's numbers.
- [Stage 2 trained notebook](FineWebEdu/CS336_FineWebEdu_Llama124M_Trained_Stage_2.ipynb): the same notebook run to 10B tokens, with the compute math redone for the whole run.
- [Inference comparison notebook](FineWebEdu/CS336_FineWebEdu_Llama124M_Inference_Comparison.ipynb): six checkpoints along the run and OpenAI's GPT-2 124M, measured the same way and compared side by side. See [Checkpoint comparison](#checkpoint-comparison).

### Why an L4

The plan was a Colab A100 40 GB, but Colab assigned an L4 in every session. The L4 uses about 1.7 compute units per hour against the A100's 5.4, so **the cost per token is about the same, but training takes 3–4 times longer**:

| | A100 40 GB (planned) | L4 (used) |
| --- | ---: | ---: |
| Speed | ~130–150k tokens/s (expected) | **39,358 tokens/s** (measured median, 23% MFU) |
| Stage 1 (3.0B tokens) | ~6 h | **20.9 h** |
| Stage 2 (7.5B more tokens) | ~14–16 h | **about 53 h** |
| The whole run (10.5B tokens) | ~21 h | **73.9 h** of training |
| Compute units for the whole run | ~110–120 | ~125 (at ~1.7 units/h) |

The L4's memory bandwidth (300 GB/s) is a fifth of the A100's, and a 124M model is small enough to be limited by bandwidth more than by compute. Its bf16 numerics are the same as the A100's, so the learning rate the sweep picked carries over unchanged. The notebook checkpoints to Drive every hour and resumes on whichever GPU the next session gets, so the slower GPU costs patience, not results.

### LR sweep

Four peak learning rates for 400 steps each (210M tokens) on the L4, with the final run's exact setup: 250 warmup steps, then a constant learning rate, as in WSD's stable phase.

| Peak LR | Validation loss at step 400 | Largest rise in loss after warmup |
| ---: | ---: | ---: |
| 6e-4 | 4.434 | 0.02 |
| 1e-3 | 4.307 | 0.08 |
| **2e-3** | **4.220** | 0.02 |
| 3e-3 | 4.323 | 0.24 (spiked as warmup ended) |

`2e-3` was lowest at every evaluation after warmup and stable. `3e-3` spiked as its learning rate approached its peak, so the stability edge lies between the two.

![Learning-rate sweep: validation and training loss for four peak learning rates](FineWebEdu/runs/lr_sweep_v1/lr_sweep.png)

Details are in [`sweep_summary.json`](FineWebEdu/runs/lr_sweep_v1/sweep_summary.json).

### Stage 1: 2.5B tokens

The full run uses a warmup–stable–decay schedule. It warms up over 250 steps, holds the learning rate at 2e-3, and at step 4,768 (2.5B tokens, about Chinchilla-optimal for 124M: [why](../README.md#the-chinchilla-rule-how-many-tokens-for-a-given-size)) keeps a permanent copy of the checkpoint. A branch from that checkpoint then decays the learning rate linearly to zero over 954 steps (0.5B tokens). The end of that branch is the **Stage 1 model**. The main run continues from the same checkpoint at 2e-3 for Stage 2.

| Milestone | Tokens | Validation loss (512 windows) | Full split (10.3M tokens) |
| --- | ---: | ---: | ---: |
| Step 400 (the sweep's 2e-3 run: 4.220) | 0.21B | 4.260 | — |
| Step 4,768, before the decay | 2.50B | 3.274 | — |
| **Step 5,722, the Stage 1 model** | **3.00B** | **3.136** | **3.126** |

![Stage 1 training curves: validation and training loss, the learning rate, and the decay branch against the stable run](FineWebEdu/runs/full_v1/stage1_2.5B/training_curves.png)

- **The decay works as WSD predicts.** Over the branch, validation loss fell by 0.138 nats. At step 5,000, on the same data, the decaying branch was at 3.242 and the stable run at 3.269.
- **Healthy training.** No loss-spike rollbacks. Near the end of warmup (steps 220–240) the gradient norm reached 11.6 and the loss rose about 0.4, the same spot where 3e-3 spiked in the sweep. It recovered by step 300. After step 400 the largest gradient norm was 0.33 and no step was clipped.
- **The early losses reproduce the sweep**, for example 6.596 at step 50 (sweep 6.591) and 4.628 at step 300 (sweep 4.619), on different batches.
- **Speed.** A median of 40,350 tokens/s at 24% MFU: 20.7 hours of training and 20.9 hours wall-clock. Extending the token cache to all 9.8B training tokens took 1 hour 40 minutes.

The Stage 1 model continues three prompts like this (temperature 0.8, top-p 0.9). It writes fluent, on-topic prose with confident factual errors:

> **The water cycle begins when** there is enough water in the sky to support life. Once it reaches its liquid form, the water is called water vapor. The water vapor is a result of the condensation of water vapor from the atmosphere. …
>
> **In mathematics, a prime number is** a prime number that has the same square root of zero as the other prime numbers. …
>
> **The French Revolution began** when the French Revolution was declared in 1789, and the United States was the first nation to ratify it. …

The [model card](FineWebEdu/runs/full_v1/stage1_2.5B/model.json) has the full samples. The [main run](FineWebEdu/runs/full_v1/stage1_2.5B/main_metrics.json) and [branch](FineWebEdu/runs/full_v1/stage1_2.5B/branch_metrics.json) metrics hold every logged loss, learning rate, gradient norm and speed. The Stage 1 model is released in [`fineweb-edu-124m-stage1-v1`](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/releases/tag/fineweb-edu-124m-stage1-v1), and the final Stage 2 model in `fineweb-edu-124m-v1` (below).

### Stage 2: to 10B tokens

The main run continued from Stage 1's step-4,768 checkpoint at 2e-3 to step 15,258 (8.0B tokens), then decayed the learning rate linearly to zero over the last 3,815 steps (2.0B tokens). The [Stage 2 trained notebook](FineWebEdu/CS336_FineWebEdu_Llama124M_Trained_Stage_2.ipynb) is the record, with the compute math worked through for this run. Its saved output covers the last training session; [`main_metrics.json`](FineWebEdu/runs/full_v1/stage2_10B/main_metrics.json) holds the whole run, every 10 steps.

| Milestone | Tokens | Validation loss (512 windows) | Full split (10.3M tokens) |
| --- | ---: | ---: | ---: |
| Step 4,768: pre-decay checkpoint | 2.50B | 3.274 | — |
| Step 5,722: the Stage 1 model | 3.00B | 3.136 | 3.126 |
| Step 15,250: last validation before the final decay | 8.00B | 3.157 | — |
| **Step 19,073: the final model** | **10.00B** | **2.994** | **2.984** |

![Stage 2 training curves: validation and training loss over 10B tokens, the learning rate, and the final decay against the Stage 1 model](FineWebEdu/runs/full_v1/stage2_10B/training_curves.png)

- **The decay did most of the late work.** Over the 5.5B stable-phase tokens from step 4,768 to step 15,250, validation loss fell by 0.118, and by only 0.008 over the last billion of them. The 2.0B-token decay then took off 0.163. The main run first went below the Stage 1 model's 3.136 at step 16,000 (8.4B tokens), about 740 steps into its own decay.
- **Healthy training.** No loss-spike rollbacks, and no clipped steps anywhere in Stage 2; the largest gradient norm was 0.24.
- **Speed.** A median of 39,153 tokens/s (23% MFU) in Stage 2: about 53 hours of training, against about 52 predicted from Stage 1's measured speed. The whole run took 73.9 hours of training, including the Stage 1 branch.
- **Data.** 10.0B tokens is 1.02 passes over the 9.82B training tokens; the second pass covers only the last ~2% of the run.

With the same prompts and sampling settings as the Stage 1 samples above (temperature 0.8, top-p 0.9, the same seed), the final model writes:

> **The water cycle begins when** rain falls and then flows through the soil. During the first part of the water cycle, rain falls on the soil. Water that falls on the surface of the soil is called rain. …
>
> **In mathematics, a prime number is** any number which is divisible by at least one more than a power of ten. The number 100, for example, is a prime number. …
>
> **The French Revolution began** when the oppressive French regime sought to develop a new world order in the world, a new empire, an entirely new set of values, a new religion, and a new way of living. …

The text stays on topic and reads as fluent prose, but the facts are still wrong: 100 is not a prime number, and stored soil water is not "rain". Three samples per model are too few to compare the two models' writing; the [checkpoint comparison](#checkpoint-comparison) below uses 16 prompts, six checkpoints and GPT-2 124M.

**The final model is released.** The [`fineweb-edu-124m-v1` release](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/releases/tag/fineweb-edu-124m-v1) has the FP16 weights, the tokenizer, the model card, the tokenized validation split and SHA-256 checksums. [`scripts/verify_release.py`](../scripts/verify_release.py) downloads them and recomputes the validation loss on a CPU: **2.9934**, against 2.9936 logged in training. The [model card](FineWebEdu/runs/full_v1/stage2_10B/model.json) and [`summary.json`](FineWebEdu/runs/full_v1/stage2_10B/summary.json) are also in the repo. The Stage 1 model is released too, in [`fineweb-edu-124m-stage1-v1`](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/releases/tag/fineweb-edu-124m-stage1-v1) with its own checksums; `python scripts/verify_release.py --stage1` checks it the same way (**3.1358** on a CPU, against 3.1359 logged). The pre-decay checkpoint and three mid-run checkpoints (steps 8,564, 11,539 and 18,993) stay on Drive; their results are in the comparison below.

### Checkpoint comparison

Lower validation loss is one measure. To see what the extra training tokens changed beyond it, the [inference comparison notebook](FineWebEdu/CS336_FineWebEdu_Llama124M_Inference_Comparison.ipynb) runs the same tests on six checkpoints from the run and on [OpenAI's GPT-2 124M](https://huggingface.co/openai-community/gpt2), the model Karpathy's [build-nanogpt](https://github.com/karpathy/build-nanogpt) measures its 124M runs against:

- **Validation loss** on the training run's 512 fixed windows and on the full held-out split (this project's models only: GPT-2 uses a different tokenizer).
- **HellaSwag**, all 10,042 validation examples, scored as in build-nanogpt: each ending's average per-token loss, lowest wins (`acc_norm`).
- **30 factual probes** ("The capital of France is" → " Paris"): how often the right answer is the model's top guess.
- **16 prompts**, greedy and three sampled seeds, 200 tokens each, with repetition (rep-4) and diversity (distinct-2) scores.

| Model | Tokens | Validation loss, 512 windows | Full split | HellaSwag acc_norm | Probes, top-1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pre-decay checkpoint | 2.50B | 3.274 | 3.264 | 27.83% | 57% |
| Stage 1 model (2.5B branch) | 3.00B | 3.136 | 3.126 | 28.62% | 67% |
| Main run, step 8,564 | 4.49B | 3.205 | 3.195 | 28.67% | 60% |
| Main run, step 11,539 | 6.05B | 3.176 | 3.167 | 29.47% | 53% |
| Main run, step 18,993 | 9.96B | 2.995 | 2.985 | 31.31% | 70% |
| **Final model** | **10.00B** | **2.994** | **2.984** | **31.19%** | **73%** |
| OpenAI GPT-2 124M | — | — | — | 29.65% | 37% |

![Validation loss, HellaSwag, factual probes and sampled-text diversity against training tokens, with GPT-2 124M as a dashed line](FineWebEdu/runs/full_v1/inference/progress.png)

- **The final model scores 1.5 points above GPT-2 124M on HellaSwag** (31.19% vs 29.65%) with the same scoring code. GPT-2's 29.65% is within 0.1 points of the 29.55% build-nanogpt reports, which checks the code. One HellaSwag run has a standard error of about ±0.46 points. GPT-2 was trained on different data (OpenAI's WebText) with a different tokenizer, so this compares the two models, not the two training recipes.
- **More tokens at a constant learning rate raised HellaSwag slowly**, from 27.83% at 2.5B tokens to 28.67% at 4.49B and 29.47% at 6.05B. The probes didn't follow (57%, 60%, 53%), but with 30 probes one fact is worth 3.3 points.
- **Loss and HellaSwag rank the checkpoints differently.** The Stage 1 model has a lower validation loss than step 11,539 (3.126 vs 3.167 on the full split) after half the tokens, because its learning rate was decayed. Step 11,539 still scores higher on HellaSwag (29.47% vs 28.62%).
- **Steps 18,993 and 19,073 show how much the measures move by chance.** They are 80 steps apart and differ by 0.12 points on HellaSwag (12 of 10,042 examples) and by one probe.
- **Every model loops under greedy decoding**, GPT-2 included: rep-4 is at least 0.3 on all 16 prompts for all seven models. Sampling at temperature 0.8 and top-p 0.9 gives more varied text. Section 13 of the notebook reads two water-cycle completions closely, including why the final model's sampled text scores rep-4 0.41: it copies its own first sentences into a bulleted list.

[`summary.csv`](FineWebEdu/runs/full_v1/inference/summary.csv) has the full table, and [`results.json`](FineWebEdu/runs/full_v1/inference/results.json) every measurement and completion.

#### Test the models yourself

The Stage 1 and final models are both released, so the comparison can be repeated without my Drive:

1. [Open the inference notebook in Colab](https://colab.research.google.com/github/xqzr2000/Stanford-CS336-Llama-Adaptation/blob/main/CS336_Colab/FineWebEdu/CS336_FineWebEdu_Llama124M_Inference_Comparison.ipynb) and select **Runtime → Change runtime type → T4** (Colab's free tier) or **L4**.
2. In Section 0, set `SOURCE = 'github'` and select **Runtime → Run all**.
3. The notebook downloads both releases and checks them against their checksums, then runs every test on the Stage 1 model, the final model and GPT-2 124M: 26 minutes on a T4, about 20 on an L4. The 512-window losses should come out within ±0.001 of the training log's 3.1359 and 2.9936.
4. Try your own prompts with all three models in the Section 11 playground.

A T4 has no fast bf16, so the notebook runs there in fp16. Run from the releases on a Colab T4, it gave the same results as the L4 run, within 0.1 points on HellaSwag:

| | L4, bf16 | T4, fp16 | Training log |
| --- | ---: | ---: | ---: |
| Stage 1 model, 512-window validation loss | 3.1359 | 3.1358 | 3.1359 |
| Final model, 512-window validation loss | 2.9936 | 2.9934 | 2.9936 |
| Stage 1 model, HellaSwag acc_norm | 28.62% | 28.67% | — |
| Final model, HellaSwag acc_norm | 31.19% | 31.25% | — |
| GPT-2 124M, HellaSwag acc_norm | 29.65% | 29.56% | — |
| GPT-2 124M, factual probes top-1 | 37% | 33% | — |

The largest change is GPT-2's probes: one of 30 facts. The T4's losses are 0.0001–0.0002 lower than the L4's and match the CPU check in [`scripts/verify_release.py`](../scripts/verify_release.py) (3.1358 and 2.9934): fp16 keeps 10 bits of precision per number against bf16's 7, so its results sit closer to full fp32.

### Run the notebooks

1. **Token cache, on a CPU runtime.** Run the [LR sweep notebook](FineWebEdu/CS336_FineWebEdu_Llama124M_LR_Sweep.ipynb) once to build the first cache and tokenizer. Then **Run all** the training notebook on a CPU runtime to extend the cache to all of `sample/10BT`. It's resumable file by file.
2. **Training, on an A100 or L4.** Select **Run all** in the training notebook. To stop, select **Runtime → Interrupt execution**: it finishes the current step and saves a checkpoint. To continue later, **Run all** again with the same `RUN_NAME`. The Stage 1 and Stage 2 notebooks' introductions have the details.
3. **Comparison, on an L4.** **Run all** the inference notebook with `SOURCE = 'drive'` to evaluate every checkpoint in the run folder, about 6 minutes each. Results are cached per checkpoint, so a rerun after a disconnect continues where it stopped.

Everything lives in `MyDrive/CS336_FineWebEdu_Llama124M/`: the token caches (about 21 GB), the run's metrics, the rolling and pre-decay checkpoints (1.4 GB each) and the exported FP16 models (0.23 GB each).

### SST-5 fine-tuning

After pretraining, the models were taught a task they never saw: label one movie-review sentence on [SST-5](https://huggingface.co/datasets/SetFit/sst5)'s five-point sentiment scale, from "very negative" to "very positive". The Stage 1 and final models and OpenAI's GPT-2 124M each went through four methods: zero-shot prompting, a linear probe on the frozen hidden states, LoRA (rank 8 on the attention's query and value projections) and full fine-tuning. For every model and trained method, 3 learning rates (more when the best sat at an end of the grid) were tried on the dev split, and the best ran with 3 seeds; the test split was read once, for the chosen settings. The [SST-5 plan](../docs/SST5-Plan.md) explains each choice.

The [run notebook](FineWebEdu/CS336_FineWebEdu_Llama124M_SST5_Finetuned.ipynb) is the record: 52 training runs and 87 minutes of training on a Colab T4, in fp16 (2.41× as fast as fp32, with the same dev accuracy within 0.4 points). SST-5 test accuracy, as mean ± standard deviation over 3 seeds in points (majority-class baseline 23.1%, random 20%):

| Method | Stage 1 (3B tokens) | Final (10B tokens) | GPT-2 124M |
| --- | ---: | ---: | ---: |
| Zero-shot | 24.6% | 27.1% | 33.3% |
| Zero-shot, calibrated | 29.2% | 26.7% | 36.3% |
| Linear probe | 42.9% ± 0.6 | 46.2% ± 0.9 | 46.7% ± 0.3 |
| LoRA | 50.3% ± 0.4 | 50.8% ± 1.2 | 50.2% ± 1.9 |
| Full fine-tuning | 51.2% ± 1.3 | **52.2% ± 1.3** | **52.2% ± 1.0** |

![SST-5 test accuracy for three models and five methods, with the spread over seeds](FineWebEdu/runs/full_v1/sst5/accuracy.png)

- **Training is what makes them classifiers.** Zero-shot, our models stay near the majority-class baseline (23.1%): they predict "positive" for most sentences. Full fine-tuning reaches 52.2%, a point below the 53.2% published for BERT-base ([Munikar et al., 2019](https://arxiv.org/abs/1910.03474)), a bidirectional model of similar size in a different setup.
- **LoRA comes within 1–2 points of full fine-tuning** while training 249,605 parameters, 0.2% of the classifier's.
- **More pretraining shows in the frozen features.** The final model's linear probe scores 3.3 points above Stage 1's. After LoRA or full fine-tuning, the gap (0.5 and 1.0 points) is within the seeds' spread.
- **GPT-2 ties our final model once trained, but leads clearly at zero-shot** (33.3% against 27.1%; 36.3% against 26.7% calibrated), although our final model scores higher on HellaSwag. That fits the guess, written before the run, that WebText holds more review-style writing than the education-filtered FineWeb-Edu; this run doesn't test the cause directly.
- **Errors are mostly one label off** (83–85% of full fine-tuning's errors). Neutral is the hardest class (26–38% recall with full fine-tuning), and "very positive" is often labelled "positive" (45–53%).
- **Released:** the classifier chosen on dev is LoRA on the final model (mean dev 50.0%, against 49.7% for full fine-tuning); its seed 2 scores **51.6%** on test. It is published in [`fineweb-edu-124m-sst5-v1`](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/releases/tag/fineweb-edu-124m-sst5-v1).

![Test confusion matrices for each model and method, rows normalized](FineWebEdu/runs/full_v1/sst5/confusion.png)

The first run's linear probe, trained on raw hidden states, didn't converge; it was rerun with standardized features, and the rerun reproduced every other number exactly. The [learning log](../docs/Learning-Progress.md) has both runs. [`summary.csv`](FineWebEdu/runs/full_v1/sst5/summary.csv) has the table above, [`results.json`](FineWebEdu/runs/full_v1/sst5/results.json) every run with its dev accuracy per epoch, [`timing.json`](FineWebEdu/runs/full_v1/sst5/timing.json) the precision measurement, and [`classifier.json`](FineWebEdu/runs/full_v1/sst5/classifier.json) the released classifier's model card.

#### Use or repeat it

- **The released classifier**, [`fineweb-edu-124m-sst5-v1`](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/releases/tag/fineweb-edu-124m-sst5-v1), holds the LoRA adapters and head (0.5 MiB), which load on top of the final model's release. `python scripts/verify_release.py --sst5` downloads both, checks the checksums and recomputes the test accuracy on a CPU.
- **Classify your own sentences:** open the [clean notebook in Colab](https://colab.research.google.com/github/xqzr2000/Stanford-CS336-Llama-Adaptation/blob/main/CS336_Colab/FineWebEdu/CS336_FineWebEdu_Llama124M_SST5_Finetuning.ipynb), choose `MODE = 'quick'` and **Run all**, then set `CLASSIFIER_FROM = 'github'` in Section 12 and run that cell again to use the published classifier.
- **Repeat the experiment:** open the same [clean notebook](FineWebEdu/CS336_FineWebEdu_Llama124M_SST5_Finetuning.ipynb) on a **T4**, choose `MODE = 'quick'` (the final model, 1 seed, the full run's learning rates, one session) or `'full'` (all three models and the grids; keep `KEEP_RESULTS_ON_DRIVE = True` so a disconnect loses at most one run), and **Run all**. Results go to `runs/full_v1/sst5/` on your Drive.
