# Stanford CS336 Llama Adaptation

**Learning to train language models from scratch, in two completed tracks on Colab: a 22.7M-parameter Transformer on TinyStories, then a 124.7M-parameter Llama-style model on 10B FineWeb-Edu tokens, evaluated on HellaSwag and fine-tuned on SST-5. A third track on Modal then trained a 1.38B-parameter model from random weights to GPT-2 XL's CORE score and fine-tuned it into a small chat model, released on Hugging Face (December 2026).**

This repository documents my hands-on study of [Stanford CS336: Language Modeling from Scratch](https://cs336.stanford.edu/) and [CMU 11-711: Advanced NLP](https://cmu-l3.github.io/anlp-fall2025/). Rather than only reading about tokenizers, Transformers, and optimization, I wanted to implement the pieces, train real models, examine their outputs, and learn what breaks when an experiment grows.

I worked on it with Claude, an AI agent that wrote most of the code. I chose the path, ran the training, set the budget and decided what the results mean, so please read this as a record of what I learned and how we used rented computing power, not as a showcase of my coding. [More on who we are](https://github.com/xqzr2000/xqzr2000#who-we-are).

The work is organized in three tracks:

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 1000}}}%%
flowchart TD
    A["<b>Learn</b> — 22.7M parameters on TinyStories"]
    B["<b>Practice</b> — 124.7M parameters on FineWeb-Edu"]
    C["<b>Challenge</b> — 1.38B parameters at GPT-2 XL's CORE score, then a chat model"]

    A --> B --> C

    style A fill:#e8f5e9,stroke:#388e3c,color:#1b5e20
    style B fill:#e3f2fd,stroke:#1976d2,color:#0d47a1
    style C fill:#fff3e0,stroke:#f57c00,color:#e65100
```

This is a learning and engineering portfolio, not an official reproduction of either course or of OpenAI's original GPT-2 training run.

## Progress at a glance

| Track | Model and data | Verified result or target | Status |
| --- | --- | --- | --- |
| **1. Learn the fundamentals** | 22.7M-parameter Transformer · TinyStories · Colab T4 | **327.68M training tokens; 1.4099 full-split validation loss** (perplexity 4.10) | **Completed** · [results](CS336_Colab/README.md#tinystories) · [model release](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/releases/tag/tinystories-v1) |
| **2. Practice at GPT-2 Small scale** | 124.7M-parameter Llama-style model · FineWeb-Edu · Colab L4 | **10.0B training tokens; 2.984 full-split validation loss** (perplexity 19.8); **31.19% HellaSwag**, against 29.65% for OpenAI's GPT-2 124M; **52.2% SST-5 accuracy** after fine-tuning, the same as GPT-2 124M | **Completed** · [results](CS336_Colab/README.md#fineweb-edu) · releases: [final model](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/releases/tag/fineweb-edu-124m-v1), [Stage 1 model](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/releases/tag/fineweb-edu-124m-stage1-v1), [SST-5 classifier](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/releases/tag/fineweb-edu-124m-sst5-v1) |
| **3. Apply the lessons at a larger scale** | 1.38B-parameter model (depth 24) · 6.93B ClimbMix tokens · 8×H100 on Modal | **DCLM CORE 0.2584**, against **0.256525** for GPT-2 XL (one run; nanochat's runs of this recipe spread 0.251–0.268); 0.6998 validation bits per byte | **Completed** (December 20, 2026): chat models on Hugging Face, [SFT](https://huggingface.co/xqzr200/Llama-CS336-Track3-1.4B-SFT) (ChatCORE 0.2096, the model of record) and [DPO](https://huggingface.co/xqzr200/Llama-CS336-Track3-1.4B-DPO) (0.2029) · [chat notebook](notebooks/Track3_Chat.ipynb) · [why](#3-track-3-a-gpt-2-xl-level-model) · [plan](docs/Plan.md) |

*Validation losses across Tracks 1 and 2 are not directly comparable: the datasets and tokenizers differ. Track 3's CORE is above GPT-2 XL's by 0.002, well inside the spread between identical runs, so it shows the model reached GPT-2 XL's level, not that it beats GPT-2 XL.*

### Check it yourself

The 124.7M model is [released](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/releases/tag/fineweb-edu-124m-v1) with its tokenizer, its tokenized validation split and SHA-256 checksums, so its headline number can be reproduced on any CPU, without a GPU, Colab or Google Drive:

```bash
git clone https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation.git
cd Stanford-CS336-Llama-Adaptation
uv run --extra cpu python scripts/verify_release.py    # or: pip install torch numpy tokenizers && python scripts/verify_release.py
```

[`scripts/verify_release.py`](scripts/verify_release.py) downloads the release (about 270 MB), checks every file against `SHA256SUMS.txt`, loads the weights with `weights_only=True` into the model class used in training, and recomputes the validation loss on the training run's 512 fixed windows. It gives **2.9934**, against **2.9936** logged during training (about 10 minutes on two CPU cores). `--stage1` checks the [Stage 1 model](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/releases/tag/fineweb-edu-124m-stage1-v1) the same way: **3.1358**, against 3.1359. `--sst5` checks the [SST-5 classifier](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/releases/tag/fineweb-edu-124m-sst5-v1): it downloads the classifier and the final model it builds on, and recomputes the accuracy on the 2,210 SST-5 test sentences in fp32, against the **51.6%** measured in fp16 on a T4. It gives **51.58%**, the same accuracy to the sentence (118 s on a CPU).

To generate text with both released models and OpenAI's GPT-2 124M side by side, [open the inference comparison notebook in Colab](https://colab.research.google.com/github/xqzr2000/Stanford-CS336-Llama-Adaptation/blob/main/CS336_Colab/FineWebEdu/CS336_FineWebEdu_Llama124M_Inference_Comparison.ipynb), set `SOURCE = 'github'` and run all. On Colab's T4, the GPU its free tier offers, the tests take about 26 minutes.

The training itself is recorded in the notebooks, with their saved outputs, and in metrics logged every 10 steps. [`scripts/plot_stage2_curves.py`](scripts/plot_stage2_curves.py) redraws the Stage 2 plot from those committed metrics.

For Track 3, [open the chat notebook in Colab](https://colab.research.google.com/github/xqzr2000/Stanford-CS336-Llama-Adaptation/blob/main/notebooks/Track3_Chat.ipynb) and run all on a T4: it downloads both chat models from Hugging Face, checks each `model.pt` against its SHA-256 and, with the same seed, gives the same answers as the [December 20 transcripts](notebooks/Track3_Chat_Transcripts_2026-12-20.md).

## 1. Starting small: build and train a 22.7M Transformer

My first goal was to understand the complete pretraining loop using something small enough to run and debug on a Google Colab T4. Inspired by **Stanford CS336 Assignment 1**, I trained a decoder-only Transformer **from random weights**, including a byte-level BPE tokenizer rather than relying on an existing model checkpoint.

The model has **22,696,448 parameters** (4 layers, width 512), a **10,000-token vocabulary**, and a 256-token context window. Its blocks use RMSNorm, RoPE, causal attention, and SwiGLU. Training uses AdamW, learning-rate warmup and decay, and FP16 mixed precision with gradient scaling on the T4.

| Experiment | Training tokens | Full-split validation loss |
| --- | ---: | ---: |
| Best run in the five-rate learning-rate sweep (`3e-3`) | 40.96M | 1.6544 |
| Full training run (`3e-3`, 40,000 steps) | **327.68M** | **1.4099** |

The longer run generated a noticeably more coherent TinyStories example than the shorter sweep checkpoint, although its stories still contain continuity mistakes. That made the training process tangible: lower held-out loss was accompanied by an observable improvement in the sampled text, without making the model reliable.

**What I learned:** implement and check the model and tokenizer; measure the effect of a learning-rate sweep; distinguish sampled loss from full-split evaluation; save tokenized data for reuse; and make checkpoints resumable when Colab sessions end.

![TinyStories training and validation curves](CS336_Colab/TinyStories/runs/learning_curves.png)

**Explore:** [trained notebook and story generator](CS336_Colab/TinyStories/CS336_TinyStories_Trained.ipynb) · [original training notebook](CS336_Colab/TinyStories/CS336_TinyStories_Training.ipynb) · [metrics](CS336_Colab/TinyStories/runs/metrics.json) · [download the released weights](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/releases/tag/tinystories-v1)

## 2. Practicing at 124M: a Llama-style model on FineWeb-Edu

The next step was to move beyond simple stories to educational web text and learn from **CMU 11-711's “Build Your Own Llama”** assignment. I adapted the Llama-style building blocks to **GPT-2 Small's approximate parameter scale**, while keeping the implementation and tokenizer specific to this project. This is **not** a GPT-2 Small architecture reproduction.

The model has **124,668,672 parameters**, 12 layers, width 768, grouped-query attention (12 query heads and 4 key/value heads), RoPE, RMSNorm, SwiGLU, a 32,000-token BPE vocabulary trained on FineWeb-Edu, and a 1,024-token context. It is pretrained from random weights on [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), using a held-out portion for validation.

I first built a reusable token cache, ran a smoke test and GPU memory/throughput probe, and tested four learning rates on a Colab L4. The sweep selected **`2e-3`** based on validation loss and stability. The full run uses bf16, gradient accumulation, and a **warmup–stable–decay (WSD)** schedule, with hourly checkpointing so training can resume across Colab sessions.

### Results

| Milestone | Tokens seen by that model | Result | Status |
| --- | ---: | --- | --- |
| Learning-rate sweep | 210M per candidate run | `2e-3` selected; validation loss **4.220** at step 400 | **Completed** |
| Stage 1: 2.5B-token checkpoint + 0.5B-token decay branch | **3.0B** | Full-split validation loss **3.126**; completed in **20.9 hours** on an L4 | **Completed** · [release](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/releases/tag/fineweb-edu-124m-stage1-v1) |
| Stage 2: continue the main run from the **2.5B pre-decay checkpoint**, then decay over the last 2.0B tokens | **10.0B** | Full-split validation loss **2.984**; **73.9 hours** of L4 training for the whole run | **Completed** · [release](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/releases/tag/fineweb-edu-124m-v1) |

The learning-rate decay did most of the visible work. After 8.0B tokens at the constant learning rate, the main run's validation loss (3.157) was still above the Stage 1 model's (3.136), which had seen only 3.0B tokens but had been decayed. The final 2.0B-token decay then took it to **2.994**, a drop of 0.163, while the 5.5B stable-phase tokens before it had gained 0.118. Both phases count: decayed from 8.0B tokens instead of 2.5B, the model ends 0.142 nats lower on the full split.

![FineWeb-Edu Stage 2 training curves: validation and training loss over 10B tokens, the learning rate, and a zoom on the final decay against the Stage 1 model](CS336_Colab/FineWebEdu/runs/full_v1/stage2_10B/training_curves.png)

Both models produce fluent, on-topic educational prose, and both still make confident factual errors: the final model's logged sample defines a prime number as a number "divisible by more than 10". That is an important part of the result: fluent text is not the same as dependable knowledge.

### Checkpoint comparison

To see what the extra tokens changed beyond the loss, an [inference notebook](CS336_Colab/FineWebEdu/CS336_FineWebEdu_Llama124M_Inference_Comparison.ipynb) runs the same tests on six checkpoints from the run and on [OpenAI's GPT-2 124M](https://huggingface.co/openai-community/gpt2): HellaSwag (all 10,042 validation examples, scored as in Karpathy's [build-nanogpt](https://github.com/karpathy/build-nanogpt)), 30 factual probes, and 16 prompts side by side.

| Model | Tokens | Full-split validation loss | HellaSwag acc_norm | Factual probes, top-1 |
| --- | ---: | ---: | ---: | ---: |
| Pre-decay checkpoint | 2.50B | 3.264 | 27.83% | 57% |
| Stage 1 model | 3.00B | 3.126 | 28.62% | 67% |
| Main run, step 11,539 | 6.05B | 3.167 | 29.47% | 53% |
| **Final model** | **10.00B** | **2.984** | **31.19%** | **73%** |
| OpenAI GPT-2 124M | — | — (other tokenizer) | 29.65% | 37% |

- **The final model scores 1.5 points above GPT-2 124M on HellaSwag** with the same code; GPT-2's score is within 0.1 points of the 29.55% build-nanogpt reports. The two models differ in training data and tokenizer, so this compares models, not recipes.
- **Loss and HellaSwag don't always agree.** The decayed Stage 1 model has a lower loss than step 11,539 after half the tokens, but step 11,539 scores higher on HellaSwag.
- **Every model, GPT-2 included, loops under greedy decoding.** Better scores haven't made the text dependable.

The [full comparison](CS336_Colab/README.md#checkpoint-comparison) has all six checkpoints, the plots and the caveats.

### SST-5 fine-tuning

The last experiment teaches the models a task they never saw: label a movie-review sentence on [SST-5](https://huggingface.co/datasets/SetFit/sst5)'s five-point sentiment scale. The Stage 1 and final models and GPT-2 124M each went through zero-shot prompting, a linear probe on the frozen hidden states, LoRA and full fine-tuning, with the learning rate chosen on the dev split for each model and 3 seeds. Test accuracy, mean ± sd over seeds (majority-class baseline 23.1%):

| Method | Stage 1 (3B tokens) | Final (10B tokens) | GPT-2 124M |
| --- | ---: | ---: | ---: |
| Zero-shot | 24.6% | 27.1% | 33.3% |
| Zero-shot, calibrated | 29.2% | 26.7% | 36.3% |
| Linear probe | 42.9% ± 0.6 | 46.2% ± 0.9 | 46.7% ± 0.3 |
| LoRA | 50.3% ± 0.4 | 50.8% ± 1.2 | 50.2% ± 1.9 |
| Full fine-tuning | 51.2% ± 1.3 | **52.2% ± 1.3** | **52.2% ± 1.0** |

- **Full fine-tuning reaches 52.2%,** a point below the 53.2% published for BERT-base, a bidirectional model of similar size, in a different setup. **LoRA comes within 1–2 points** while training 0.2% of the parameters.
- **More pretraining shows in the frozen features** (the final model's probe is 3.3 points above Stage 1's), but after fine-tuning the difference is within the seeds' spread.
- **GPT-2 124M ties the final model once trained, but leads at zero-shot** (33.3% against 27.1%), although the final model scores higher on HellaSwag.

The [SST-5 section of the Colab guide](CS336_Colab/README.md#sst-5-fine-tuning) has the plots, the error analysis and the caveats. The classifier chosen on dev, LoRA on the final model (51.6% test accuracy), is [released](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/releases/tag/fineweb-edu-124m-sst5-v1).

**What I learned:** adapt a model architecture instead of only scaling the parameter count; tokenize and validate billions of tokens consistently; use bf16-capable hardware to avoid FP16's range limits at high learning rates; select training settings with measured throughput and validation loss; and design a training schedule that supports branching, comparison, and recovery.

**Explore:** [learning-rate sweep notebook](CS336_Colab/FineWebEdu/CS336_FineWebEdu_Llama124M_LR_Sweep.ipynb) · [Stage 1 trained notebook](CS336_Colab/FineWebEdu/CS336_FineWebEdu_Llama124M_Trained_Stage_1.ipynb) · [Stage 2 trained notebook](CS336_Colab/FineWebEdu/CS336_FineWebEdu_Llama124M_Trained_Stage_2.ipynb) · [sweep metrics](CS336_Colab/FineWebEdu/runs/lr_sweep_v1/sweep_summary.json) · [Stage 1 run metrics](CS336_Colab/FineWebEdu/runs/full_v1/stage1_2.5B/branch_metrics.json) · [Stage 2 run metrics](CS336_Colab/FineWebEdu/runs/full_v1/stage2_10B/main_metrics.json) · [inference comparison notebook](CS336_Colab/FineWebEdu/CS336_FineWebEdu_Llama124M_Inference_Comparison.ipynb) · [comparison results](CS336_Colab/FineWebEdu/runs/full_v1/inference/summary.csv) · [SST-5 notebook](CS336_Colab/FineWebEdu/CS336_FineWebEdu_Llama124M_SST5_Finetuning.ipynb) and [its full run](CS336_Colab/FineWebEdu/CS336_FineWebEdu_Llama124M_SST5_Finetuned.ipynb) · [SST-5 results](CS336_Colab/FineWebEdu/runs/full_v1/sst5/summary.csv) · releases: [final](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/releases/tag/fineweb-edu-124m-v1), [Stage 1](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/releases/tag/fineweb-edu-124m-stage1-v1), [SST-5 classifier](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/releases/tag/fineweb-edu-124m-sst5-v1) · [full Colab guide](CS336_Colab/README.md#fineweb-edu)

## 3. Track 3: a GPT-2 XL-level model

Track 3 was the step up: write a modern multi-GPU trainer, train a ~1–1.4B-parameter model on one Modal 8×H100 node until it matches GPT-2 XL's DCLM CORE score (**0.256525**, the reference in nanochat's [GPT-2 speedrun](https://github.com/karpathy/nanochat/blob/master/dev/LEADERBOARD.md)), then fine-tune it into a small chat model. It was planned at **USD 180–265**, with a hard limit of **USD 300**, in phases that each had a spending cap and a gate. **Result, December 20, 2026: pretraining reached GPT-2 XL's CORE.** The depth-24 model (1,384,122,122 parameters, 729,810,624 of them counted for scaling) trained on 6,933,184,512 ClimbMix tokens in 6,612 steps of 1,048,576 tokens, in 2.46 hours of training on one 8×H100 node, at a median 1.28 s a step (about 818,000 tokens/s, 49% MFU) and 54 GB per GPU, with no loss spikes. It scored **CORE 0.2584** on all 22 tasks, every example, against GPT-2 XL's 0.256525, and 0.6998 validation bits per byte. That is one run: nanochat's seven runs of this recipe scored 0.251–0.268 (mean 0.257), so the honest reading is "at GPT-2 XL's level". Modal's bill for December, all of Track 3 so far (the data, smoke runs, pilot, rehearsal, a full run cancelled at step 342, and this run), is **USD 126.64**, or USD 96.64 after Modal's USD 30 monthly credit. The chat models (Phase 6) added USD 29.46, so **all of Track 3 cost USD 156.10** (USD 126.10 paid), against a USD 300 limit. The cancelled attempt, the fix and the per-task scores are in the [learning log](docs/Learning-Progress.md) and the [Modal journal](docs/cloud-walker-Modal.md).

**Chat with it.** The chat models are on Hugging Face under CC BY-NC 4.0: [`Llama-CS336-Track3-1.4B-SFT`](https://huggingface.co/xqzr200/Llama-CS336-Track3-1.4B-SFT), the model of record (ChatCORE 0.2096), and its DPO version [`Llama-CS336-Track3-1.4B-DPO`](https://huggingface.co/xqzr200/Llama-CS336-Track3-1.4B-DPO) (0.2029). The [chat notebook](notebooks/Track3_Chat.ipynb) runs both on a free Colab T4, and the [transcripts](notebooks/Track3_Chat_Transcripts_2026-12-20.md) show what to expect: fluent answers with confident mistakes. The names start with "Llama" because part of the fine-tuning data was written by Llama 3.1, whose licence asks for that ([data licence](docs/Plan.md#data-licence)).

**Before the GPU runs, December 19, 2026:** Phase 1 was done. The data pipeline ([`track3/`](track3)) tokenized 220 ClimbMix shards into **11,851,623,260 training tokens** and one validation shard into 54,051,546, on Modal CPUs (190 shards in about 8 minutes for USD 0.85, then 30 more), and every file passed its checks. The tokenizer and the manifest are in [`track3/assets/`](track3/assets): re-tokenizing the validation shard with them reproduces Modal's file byte for byte. No GPU run has started. In Phase 2, the model, optimizer, CORE evaluation and the chat model's generation and ChatCORE match nanochat's exactly; the trainer, SFT, DPO, the float16 export and the Modal launcher are written and tested on CPUs. The pilot (Phase 3) is next.

**Paused, then restarted (December 2026).** On December 6 I paused Track 3 for money and time. GPT-2 XL's score was a learning milestone, not a model I needed. At this budget the result would be a ~1.4B model far weaker than open models of its size: SmolLM2-1.7B, for example, was trained on about a thousand times more tokens than this plan. The money went to [SmolOCR](https://github.com/xqzr2000/Russells_SmolOCR) instead.

On December 18, Anthropic [announced](https://www.anthropic.com/news/expanding-safeguards-ai-research) that, starting with its next Opus model, Claude will block requests about LLM pretraining data, tokenizers, model architectures, optimizers and scaling, at all model sizes. I build this project with Claude's help, and Track 3 is that kind of work. Its later phases, the long run and its problems, are where I would need the most help. So on December 19 I postponed SmolOCR and moved its USD 300 here, to build Track 3 while that help is available. The model will still be weaker than today's open models of its size. What the work teaches, writing multi-GPU training, the Muon optimizer and CORE evaluation, is still not covered by the completed tracks or by SmolOCR.

**What the restart changed:**

- **Data.** The pretraining data is NVIDIA's ClimbMix, which got nanochat to GPT-2's score about 27% sooner than FineWeb-Edu.
- **Licence.** ClimbMix is licensed CC BY-NC 4.0, so Track 3's weights are released under that licence, while the code stays MIT ([data licence](docs/Plan.md#data-licence)).
- **Recipe.** The tokenizer reserves nanochat's chat tokens, and three engineering checks from the [research notes](docs/Track3-Research.md) were added. A per-head attention gate was to be tested in the rehearsal; that A/B was dropped before the full run, so the gate stayed off.
- **Code first.** The code for every phase was written and tested before the first GPU run; only the data preparation, on Modal CPUs, ran before that. A full runbook, a troubleshooting guide and a runnable [walkthrough notebook](notebooks/Track3_Walkthrough.ipynb) come with it, so the run can be finished without Claude's help if that help stops partway ([plan](docs/Plan.md#working-without-claude)).

**The record:** [Track 3 plan](docs/Plan.md), with why GPT-2 XL, how today's small models compare and the cost model · [research notes](docs/Track3-Research.md), outside findings and the decisions on them · [paid-run checklist](docs/Runbook.md) · [Modal infrastructure journal](docs/cloud-walker-Modal.md) · the [learning log](docs/Learning-Progress.md), which shows how the plan was made, why it was paused and why it restarted.

## 4. Why GPT-2, and my understanding of the scaling law

The three model sizes came from several sources at once: Stanford CS336 Assignment 1 (a small model on TinyStories), CMU 11-711's Build Your Own Llama assignment (a Llama-style model), Andrej Karpathy's GPT-2 work ([build-nanogpt](https://github.com/karpathy/build-nanogpt) at 124M, the [llm.c 1.6B reproduction](https://github.com/karpathy/llm.c/discussions/677) and [nanochat](https://github.com/karpathy/nanochat)'s GPT-2 XL target), and the GPT-2 family itself.

### GPT-2, then the scaling-law paper

OpenAI released GPT-2 in four sizes over 2019: 124M with the paper in February, 355M in May, 774M in August and 1.5B in November ([release report](https://arxiv.org/abs/1908.09203); the paper's Table 2 lists them as 117M, 345M, 762M and 1542M). The [paper](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) already showed the trend: WebText training and test performance improved together as the model grew, and all four sizes still underfit WebText.

Eleven weeks after the 1.5B release, in January 2020, OpenAI published [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361) (Kaplan et al.). It trains its own models rather than studying the GPT-2 checkpoints, but on GPT-2's setup: WebText2, an extended version of GPT-2's WebText, the same 50,257-token BPE and 1,024-token context, and models from 768 to 1.5 billion non-embedding parameters, up to about GPT-2 XL's size. Four of its ten authors (Radford, Wu, Child and Amodei) were also GPT-2 authors. GPT-2 showed that bigger was better; the paper measured how much:

- Loss falls as a smooth power law in parameters (N), training tokens (D) and compute (C), across more than seven orders of magnitude.
- Size matters much more than shape: depth against width changes little.
- Larger models are more sample-efficient: they reach the same loss with fewer tokens.
- Extra compute should go mostly into a larger model (N ∝ C^0.73), and only a little into more data.

The last point was later revised, and the revision is the rule this project actually used.

### The Chinchilla rule: how many tokens for a given size

[Hoffmann et al. (2022)](https://arxiv.org/abs/2203.15556) trained over 400 models to find the best split of a fixed compute budget, C ≈ 6 · N · D, between parameters and tokens. They found that both should grow at about the same rate, N ∝ C^0.5 and D ∝ C^0.5 (0.46–0.54 across their three methods, against Kaplan's N ∝ C^0.73 and D ∝ C^0.27), and that many large models of the time were undertrained. Their compute-optimal estimates work out to about **20 tokens per parameter**; their 70B Chinchilla model, trained on 1.4T tokens, follows it. As a sizing rule, explained with this run's numbers in section 8 of the [Stage 1 notebook](CS336_Colab/FineWebEdu/CS336_FineWebEdu_Llama124M_Trained_Stage_1.ipynb):

$$D \approx 20 \cdot N$$

with more than 20 tokens per parameter when overtraining a small model on purpose, trading extra training compute for a better model at the same size. Against that rule:

- **Track 1** trained on 327.68M tokens (40,000 steps × 32 sequences × 256 tokens), about 14 per parameter, short of the ~454M the rule gives for 22.7M parameters.
- **Track 2** used the rule to place Stage 1: 20 × 124.7M ≈ 2.49B, so the stable learning rate ran for 2.5B tokens before the Stage 1 decay branch (3.0B in all, 24 per parameter). Stage 2 then overtrained on purpose to 10.0B tokens, 80 per parameter.
- **Track 3's** classic version would follow the rule: about 30B tokens for a GPT-2 XL-sized model, close to llm.c's 32B. It followed nanochat's modern recipe instead, and reached GPT-2 XL's CORE score on 6.93B ClimbMix tokens: 9.5 per parameter that does the scaling work, 5.0 counting the value embeddings too ([Plan](docs/Plan.md)).

So 20 is a starting point, not a law: it is the compute-optimal ratio for Hoffmann et al.'s recipe and data, and it says nothing about the cost of running the model afterwards. That is why today's small models go far past it: SmolLM2-1.7B was trained on about 6,500 tokens per parameter.

### Climbing the same ladder

My plan followed GPT-2's ladder: start with a model small enough to understand line by line, move to GPT-2's entry size, then aim at its largest.

| | Track 1 | Track 2 | Track 3 |
| --- | --- | --- | --- |
| Parameters | 22.7M | 124.7M | 1.38B (0.73B counted for scaling), aimed at GPT-2 XL (1.5B) |
| Training tokens | 327.68M | 10.0B | 6.93B |
| Tokens per parameter | 14 | 80 | 5.0 (9.5 per scaling parameter, the ratio nanochat's recipe sets) |
| Training compute, ≈ 6 × parameters × tokens | 4.5 × 10¹⁶ FLOPs | 7.5 × 10¹⁸ FLOPs | 5.8 × 10¹⁹ FLOPs |
| Hardware and training time | Colab T4, about 2.1 h | Colab L4, 73.9 h | 8×H100, 2.46 h |
| What the text shows | Grammatical children's stories with continuity slips | Fluent educational prose with confident factual errors | Fluent, well-organised chat answers with confident factual errors and almost no arithmetic ([transcripts](notebooks/Track3_Chat_Transcripts_2026-12-20.md)) |

**Ability grew with size.** After 41M tokens, the 22.7M model wrote broken sentences ("The red bird flew fast and the green kite.") and drifted between characters. After 328M tokens it wrote grammatical stories with a clear plot, but it still lost track of details. The 124.7M model writes fluent prose about the topics in its educational web data, yet it makes confident errors of fact and logic, and loops under greedy decoding: its logged sample defines a prime number as a number "divisible by more than 10". Each size step changed the kind of mistake, not only how often it happened.

**Within each size, ability grew with tokens.** Eight times more tokens took Track 1's full-split validation loss from 1.6544 to 1.4099. In Track 2, going from 3.0B to 10.0B tokens took it from 3.126 to 2.984, HellaSwag from 28.62% to 31.19% and the factual probes from 67% to 73% ([checkpoint comparison](#checkpoint-comparison)). The learning-rate decay did much of that work, so the token count is not the only variable. Track 2's 80 tokens per parameter is four times the Chinchilla ratio, and the loss was still falling: training past compute-optimal kept buying a better 124.7M model, as it does for today's small models.

**Compute grew faster than ability.** From 22.7M to 124.7M parameters, the training compute grew about 170 times, but the training time only 35 times, because the L4 is faster than the T4. The step from 124.7M to 1.38B took only about 8 times more compute again (5.8 × 10¹⁹ FLOPs), because Track 3 used fewer tokens per parameter, but it no longer fit the hardware I had:

- **Memory.** AdamW with FP32 weights, gradients and optimizer state needs about 16 bytes per parameter: about 22 GB for 1.4B parameters, nearly all of an L4's 24 GB before any activations.
- **Time.** At Track 2's measured L4 speed (about 29 TFLOP/s), the run would have taken about 560 hours, or 56 of my 10-hour Colab sessions. On 8×H100 it took 2.46 hours.

That is why Track 3 needed a rented 8×H100 node, and why I had to think twice before spending money on it ([why I paused it, then restarted it](#3-track-3-a-gpt-2-xl-level-model)).

### What the journey taught me

My three tracks are not a controlled scaling experiment. Kaplan et al. kept the data and tokenizer fixed and changed one thing at a time; my models differ in dataset, tokenizer and architecture, so their losses can't sit on one curve or give an exponent. What the tracks gave me is the experience behind each term of the law: more tokens lowered the loss within a model (D), a larger model changed what it could write (N), and every step cost about parameters × tokens in compute (C), which is where the ladder stopped. GPT-2's four sizes showed OpenAI the trend that the scaling-law paper turned into equations; climbing three sizes of my own showed me the same trend at my scale, up to the point where my budget ends.

## 5. What this repository demonstrates

Across the completed experiments, the main skills I wanted to practice—and document with evidence—are:

- **Model implementation:** decoder-only Transformers, BPE tokenization, causal attention, RoPE, RMSNorm, SwiGLU, and grouped-query attention.
- **Experimental design:** controlled learning-rate sweeps, held-out validation, saved metrics, model sampling, and comparisons across training budgets, including a HellaSwag evaluation checked against an outside model (OpenAI's GPT-2 124M), and a fine-tuning comparison (zero-shot, linear probe, LoRA, full fine-tuning) with settings chosen on a dev split, 3 seeds, and test results read only for the chosen settings.
- **Training systems:** mixed precision, gradient accumulation, GPU memory and throughput probes, reusable token caches, and resumable checkpoints.
- **Reproducibility:** recorded model configurations, tokenizer hashes, dataset manifests, training curves, saved notebook outputs, and checksummed model releases with a script that reproduces their validation losses.
- **Resource decisions:** using Colab T4/L4 where possible, measuring rather than assuming GPU speed, and planning cloud spending around explicit stop/go checks: Track 3 cost USD 156.10 against a USD 300 limit.

Distributed training on 8 GPUs, the Muon optimizer, CORE evaluation and post-training at the 1.4B scale (SFT, DPO and ChatCORE) now have measured results too: Track 3's runs of December 20, 2026, with both chat models released and a notebook that reproduces their answers.

## 6. Repository guide

```text
Stanford-CS336-Llama-Adaptation/
├── README.md
├── LICENSE                              # MIT
├── CS336_Colab/
│   ├── README.md                        # Experiments, plots, results, and Colab instructions
│   ├── TinyStories/                     # 22.7M model: training, trained demo, run metrics
│   └── FineWebEdu/                      # 124.7M model: LR sweep, Stage 1 and 2, inference comparison, SST-5, run metrics
├── docs/
│   ├── Plan.md                          # Track 3 plan: why GPT-2 XL, recipe, data licence, phases, budget
│   ├── Track3-Research.md               # Outside findings for Track 3, and the decisions on them
│   ├── SST5-Plan.md                     # SST-5 fine-tuning plan: methods, settings, hypotheses
│   ├── Runbook.md                       # Checks for Track 3's paid training runs
│   ├── Learning-Progress.md             # Chronological experiments and troubleshooting
│   ├── cloud-walker-Modal.md            # Modal infrastructure and spending lessons
│   └── huggingface/                     # Model cards of the two Track 3 chat models on Hugging Face
├── track3/                              # Track 3 code, one package: data pipeline (Phase 1); model, optimizer, loader, checkpoints, trainer, CORE, chat engine, ChatCORE, SFT, DPO, export, Modal launcher (Phase 2)
│   └── assets/                          # Phase 1 results: the trained tokenizer and the token-file manifest
├── tests/                               # CPU tests for track3/
├── notebooks/
│   ├── Track3_Walkthrough.ipynb         # Runs each piece of Track 3 at tiny scale on Colab, with explanations
│   ├── Track3_Chat.ipynb                # Chat with the released Track 3 models on a free Colab T4
│   └── Track3_Chat_Transcripts_2026-12-20.md   # Both chat models on the same prompts, mistakes marked
├── scripts/
│   ├── verify_release.py                # Download a 124.7M release and reproduce its validation loss on a CPU (--sst5: the classifier's test accuracy)
│   ├── plot_stage2_curves.py            # Redraw the Stage 2 plot from the committed metrics
│   └── hf_upload_track3.py              # Check the Track 3 chat-model exports and upload them to Hugging Face
├── .devcontainer/                       # Development environment configuration
├── pyproject.toml                       # Python project dependencies and tooling
└── uv.lock                              # Dependency lockfile
```

**Try a completed model:** open the [TinyStories trained notebook in Colab](https://colab.research.google.com/github/xqzr2000/Stanford-CS336-Llama-Adaptation/blob/main/CS336_Colab/TinyStories/CS336_TinyStories_Trained.ipynb), set `MODE = "generate"` and `GENERATE_FROM = "github"`, then run the notebook. The released model can generate short stories on a CPU runtime without retraining.

For the FineWeb-Edu models, [open the inference comparison notebook in Colab](https://colab.research.google.com/github/xqzr2000/Stanford-CS336-Llama-Adaptation/blob/main/CS336_Colab/FineWebEdu/CS336_FineWebEdu_Llama124M_Inference_Comparison.ipynb), set `SOURCE = 'github'` and run all on a T4 or an L4: it downloads the [final](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/releases/tag/fineweb-edu-124m-v1) and [Stage 1](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/releases/tag/fineweb-edu-124m-stage1-v1) releases and compares them with GPT-2 124M. To check a release's validation loss on a CPU, run [`scripts/verify_release.py`](scripts/verify_release.py) (see [Check it yourself](#check-it-yourself)). To classify your own sentences with the SST-5 classifier, open the [SST-5 notebook in Colab](https://colab.research.google.com/github/xqzr2000/Stanford-CS336-Llama-Adaptation/blob/main/CS336_Colab/FineWebEdu/CS336_FineWebEdu_Llama124M_SST5_Finetuning.ipynb) and follow the [Colab guide](CS336_Colab/README.md#use-or-repeat-it). The [Colab guide](CS336_Colab/README.md#fineweb-edu) explains how to repeat the training run.

## 7. Status and what's next

**Tracks 1 and 2 are complete.** SST-5 fine-tuning was their last experiment, and the three FineWeb-Edu releases (the final model, the Stage 1 model and the SST-5 classifier) each have a CPU check that reproduces their headline number. Small-scale SFT and DPO on the 124.7M model were dropped: post-training belongs with a model large enough for its answers to mean something.

Track 3 restarted on December 19, 2026 ([why](#3-track-3-a-gpt-2-xl-level-model)) and was completed on December 20, in the order it was planned:

1. **The code for every phase first,** written and tested before any GPU run: the data pipeline, the multi-GPU trainer, evaluation and the post-training code, with the runbook and walkthrough notebook. Then the Modal pipeline behind small, testable milestones: smoke runs, a pilot that measured throughput and cost, and a depth-12 rehearsal, before the 1.4B run.
2. **The model:** pretraining to CORE 0.2584 against GPT-2 XL's 0.256525, then SFT into a chat model and DPO, compared on ChatCORE. DPO learned its preferences but scored lower, so the SFT model is the one of record.
3. **Honest reporting:** one run, one score, inside the spread of identical runs; the cancelled first attempt and its fix; the chat models' mistakes in [transcripts](notebooks/Track3_Chat_Transcripts_2026-12-20.md); both models released with their limits stated ([learning log](docs/Learning-Progress.md)).

**After Track 3.** Pretraining a ~1B model from scratch here, then adapting a pretrained model of that size (SmolLM2-1.7B) into [SmolOCR](https://github.com/xqzr2000/Russells_SmolOCR), a document-OCR model, makes one journey from random weights to a working application. With Track 3 done, SmolOCR is the next step.

The broader goal is to understand **how a language model is built, trained, evaluated, and operated**, not just to produce a larger checkpoint. This README records the milestones; the notebooks, metrics, and [learning log](docs/Learning-Progress.md) show the work behind them.

## Course materials and references

- [Stanford CS336: Language Modeling from Scratch](https://cs336.stanford.edu/) and [Assignment 1: Basics](https://github.com/stanford-cs336/assignment1-basics) — tokenizer, Transformer, training loop, and evaluation foundations.
- [CMU 11-711: Build Your Own Llama](https://cmu-l3.github.io/anlp-fall2025/assignments/assignment1) — Llama-style architecture and downstream fine-tuning ideas.
- [OpenAI GPT-2 paper (2019)](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) and [GPT-2 1.5B release](https://openai.com/index/gpt-2-1-5b-release/) — historical model and release context.
- [Kaplan et al. (2020), Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361) — loss as a power law in parameters, data and compute, measured on GPT-2's setup.
- [Hoffmann et al. (2022), Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) — why parameter count and training-token budget must be considered together.
- [Andrej Karpathy's nanochat](https://github.com/karpathy/nanochat) and [GPT-2 benchmark leaderboard](https://github.com/karpathy/nanochat/blob/master/dev/LEADERBOARD.md) — modern training and CORE evaluation references for the third track.

This is an independent educational adaptation. The course names and third-party projects are credited as sources of learning and technical reference, not as endorsements of these experiments.

**License:** the code and the model weights of Tracks 1 and 2 are under the [MIT License](LICENSE). The FineWeb-Edu models are trained on [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), which is released under the [ODC-By 1.0 license](https://opendatacommons.org/licenses/by/1-0/) and is also subject to [CommonCrawl's Terms of Use](https://commoncrawl.org/terms-of-use). Track 3's chat models are released under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), the licence of their training data, NVIDIA's [ClimbMix](https://huggingface.co/datasets/nvidia/Nemotron-ClimbMix) ([why](docs/Plan.md#data-licence)).
