# Plan: SST-5 fine-tuning of the 124.7M models

Take the pretrained 124.7M model, which only knows how to **predict the next token**, and teach it to **read a movie-review sentence and label its sentiment on a five-point scale**. Then measure how well it does on sentences it has never seen. That tells us how much useful knowledge pretraining put into the model.

**Status:** planned. No SST-5 code exists yet. The work runs in a new notebook in [`CS336_Colab/FineWebEdu/`](../CS336_Colab/FineWebEdu/), designed for a Colab T4. SST-5 is the last piece of Tracks 1 and 2; after it, the repository pauses until [Track 3](Plan.md).

## Why do this

1. **It tests what pretraining learned.** Validation loss says the model predicts web text well. SST-5 asks whether that skill carries over to a task it was never trained for.
2. **It continues the checkpoint comparison.** Two models from the same run are released: the [Stage 1 model](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/releases/tag/fineweb-edu-124m-stage1-v1) (3.0B tokens: 2.5B before the learning-rate decay, plus a 0.5B-token decay branch) and the [final model](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/releases/tag/fineweb-edu-124m-v1) (10.0B tokens). The final model was better on validation loss and HellaSwag. Does it also fine-tune better? OpenAI's GPT-2 124M comes back as the outside reference, as in the [inference comparison](../CS336_Colab/README.md#checkpoint-comparison).
3. **It's part of the course this project adapts.** [CMU 11-711's "Build Your Own Llama"](https://cmu-l3.github.io/anlp-fall2025/assignments/assignment1) uses SST (5-class sentiment of single movie-review sentences) and CFIMDB (binary sentiment of full reviews), with zero-shot prompting, full fine-tuning and LoRA. This plan does SST-5 only and adds a linear probe.
4. **It practises skills Track 3 will need:** a new head, a small learning rate, picking settings on a dev split, and watching for overfitting on a small dataset.

## The task

**SST** is the Stanford Sentiment Treebank (Socher et al., 2013): single sentences from Rotten Tomatoes movie reviews, each labelled by people. **SST-5** keeps all five labels: 0 very negative, 1 negative, 2 neutral, 3 positive, 4 very positive.

The data is [`SetFit/sst5`](https://huggingface.co/datasets/SetFit/sst5) at revision `e51bdcd8cd3a30da231967c1a249ba59361279a3`, the revision the repository's earlier SST-5 code pinned (`llama_lab/evaluate.py`, removed in commit `9fa8194`).

| Split | Sentences | Used for |
| --- | ---: | --- |
| train | 8,544 | Updating the model |
| validation (dev) | 1,101 | Every choice: learning rate, epoch, prompt wording, which run to release |
| test | 2,210 | One final measurement per chosen model and method |

Two-way sentiment (SST-2) is nearly solved. Five-way isn't: "negative" vs "very negative", or "neutral" vs "positive", is hard for people too, and the labels are noisy. **The metric is accuracy**: the share of test sentences whose predicted label is exactly right.

## How a next-token model becomes a classifier

At every position the model produces a **hidden state**, a vector of 768 numbers that summarizes everything read so far. For classification, a new linear layer turns the hidden state at the last token into five scores:

```text
"A charming, well-acted story." <|endoftext|>
                                     │
                         hidden state at the last token (768 numbers)
                                     │
                       new linear layer: 768 → 5 scores
                                     │
            softmax → [0.02, 0.05, 0.10, 0.63, 0.20] → predict 3 (positive)
```

- **Why the last token?** The model is causal, so only the last position has read the whole sentence. The earlier code appended `<|endoftext|>` and used that position.
- **Last real token, not last position.** Batches are padded on the right, so the code picks each sentence's own end-of-text position. Each model uses its own tokenizer and end-of-text token (32,000-entry vocabulary for ours, 50,257 for GPT-2).
- **The new layer** has 768 × 5 + 5 = 3,845 parameters and starts random. Training uses cross-entropy over the 5 classes.

## Four methods

All four run on all three models.

| Method | What gets trained | What it tells you |
| --- | --- | --- |
| **Zero-shot prompting** | Nothing | Whether the model "knows" sentiment without any training |
| **Linear probe** | Only the new 768 → 5 layer | How much sentiment information the pretrained hidden states already hold |
| **LoRA** | Low-rank additions to the attention weights, plus the head | Whether a small fraction of the parameters is enough |
| **Full fine-tuning** | Every weight, plus the head | The best the model can do; also the easiest to overfit |

**Zero-shot.** A prompt such as `Review: … / Sentiment (terrible, bad, okay, good, great):`, then compare the model's probability of each answer word, as in the HellaSwag scoring. These are base models that were never trained to follow instructions, so expect results near the majority-class baseline. The prompt wording is chosen on dev. A calibrated score is reported too: a small model often prefers some answer words whatever the review says, so each answer word's probability is divided by its probability after an empty review ("N/A"), as in [Zhao et al., 2021](https://arxiv.org/abs/2102.09690).

**Linear probe.** The model is frozen, so each sentence's hidden state is computed once per model and saved. Training the head on the saved vectors takes seconds.

**LoRA** ([Hu et al., 2021](https://arxiv.org/abs/2106.09685)). Instead of changing a weight matrix W, learn a small correction B·A added to it, with A and B of rank 8. Our own small module, applied to the attention's query and value projections. Hugging Face's GPT-2 stores those weights in a `Conv1D` layer, transposed compared with `nn.Linear`, so the module handles that case.

**The gap between the linear probe and full fine-tuning** is the interesting one. A small gap means pretraining already arranged the hidden states so that sentiment is easy to read off. A large gap means the model had to reorganize itself for the task.

## Reference points

| Reference point | SST-5 test accuracy | Source |
| --- | ---: | --- |
| Random guessing | 20% | 5 classes |
| Always predict the most common class | computed by the notebook | — |
| BERT-base (110M, bidirectional) | 53.2% | [Munikar et al., 2019](https://arxiv.org/abs/1910.03474) |
| BERT-large | 55.5% | Munikar et al., 2019 |
| RoBERTa-large | 60.2% | [Cheang et al., 2020](https://arxiv.org/abs/2005.13619) |

BERT-base is roughly our size, but it reads in both directions and was built for this kind of task; a 124.7M left-to-right model isn't expected to match it. There is no published number for a model like ours, which is what the experiment measures. The fair comparisons are inside our own table: Stage 1 vs final vs GPT-2 124M, with the same method and the same tuning effort.

## How the experiment runs

### Learning rates, chosen fairly

The comparison is between models, so no model should lose because a learning rate was tuned for another. For each **model × trained method**:

1. Try 3 learning rates with 1 seed, keep the best epoch of each, and pick the rate with the best dev accuracy.
2. Run 3 seeds at that rate. Report mean and spread on dev, then run test once.

| Method | Learning rates | Max epochs |
| --- | --- | ---: |
| Linear probe | 1e-3, 3e-3, 1e-2 | 20 (on saved hidden states) |
| LoRA (rank 8, alpha 16) | 1e-4, 3e-4, 1e-3 | 5 |
| Full fine-tuning | 1e-5, 3e-5, 1e-4 | 4 |

If the winning rate sits at the edge of its grid, the grid is extended. Shared settings: AdamW, gradient clipping at 1.0, dropout 0.1 before the head, batch size 32, sentences cut at 128 tokens. After each epoch, dev accuracy is measured and the best epoch's weights are kept. (The earlier code used 3e-5, dropout 0.1 and 128 tokens.)

### Seeds and run count

A seed fixes the head's starting weights, dropout and the order of training sentences. With 2,210 test sentences, one run's accuracy has a standard error of about ±1 point, and seeds can move fine-tuning results by more than that. Zero-shot has no randomness and runs once per model.

| Method | Grid (1 seed) | Seeds | Per model | 3 models |
| --- | ---: | ---: | ---: | ---: |
| Zero-shot | — | — | 1 | 3 |
| Linear probe | 3 | 3 | 6 | 18 |
| LoRA | 3 | 3 | 6 | 18 |
| Full fine-tuning | 3 | 3 | 6 | 18 |

A grid run can double as seed 1, saving 9 runs. The time per epoch is measured on the first run rather than estimated here.

### Hardware and precision

Designed for a **Colab T4**, the GPU of Colab's free tier, so readers can repeat it. The T4 has no fast bf16, so the options are fp32, or fp16 with loss scaling (`torch.amp.GradScaler`). fp32 is simpler and fits easily: weights, gradients and AdamW state take about 2 GB of the T4's 15 GB. fp16 uses the T4's tensor cores and may be much faster across ~50 runs. **One full fine-tuning epoch is timed both ways on the T4, and the faster one is kept** if its dev accuracy matches.

### Sessions and readers

- Each run's results are saved to Drive when it finishes, and finished runs are skipped on restart, so a session that ends partway through the grid loses at most one run.
- A **quick mode** for readers: the final model only, 1 seed, the chosen learning rates, all four methods, in one free Colab session. The full grid is one setting away.

### Honest evaluation and saved results

Every choice is made on **dev**. **Test** runs once per chosen model and method, at the end; looking at test while still choosing would make its number optimistic.

Saved to `CS336_Colab/FineWebEdu/runs/`: dev accuracy per epoch, the chosen learning rate and epoch, test accuracy (mean and spread over seeds), a confusion matrix, and all settings and seeds. For zero-shot: the chosen prompt, and accuracy with and without calibration.

## Hypotheses, written before any run

- Full fine-tuning beats LoRA, LoRA beats the linear probe, and the linear probe beats zero-shot.
- The final model beats the Stage 1 model, as it did on validation loss and HellaSwag.
- **GPT-2 124M may beat both of our models here,** even though the final model scored higher on HellaSwag (31.19% vs 29.65%). FineWeb-Edu is filtered for educational text, which likely removes much opinionated, review-style writing; GPT-2's WebText, built from pages linked on Reddit, probably holds more of it. That would be a finding about pretraining data.
- Most errors fall between neighbouring labels (negative ↔ very negative, neutral ↔ positive), not between opposites.
- Full fine-tuning overfits quickly on 8,544 sentences; dev accuracy may peak after 1–2 epochs.
- Zero-shot sits near the majority-class baseline, and calibration helps somewhat.

## Decisions (December 4, 2026)

| Question | Decision |
| --- | --- |
| Models | Stage 1 (3.0B tokens), final (10.0B tokens), and OpenAI's GPT-2 124M as the outside reference |
| Methods | Zero-shot, linear probe, LoRA, full fine-tuning |
| Seeds | 3 per setting (zero-shot: 1) |
| Learning rates | A small grid per model and method with 1 seed, picked on dev; then 3 seeds |
| Hardware | A Colab T4 |
| Precision | Time one epoch in fp32 and in fp16 with `GradScaler`, then choose |
| LoRA | Our own module, rank 8, on query and value projections, with handling for GPT-2's `Conv1D` |
| Zero-shot | Prompt picked on dev; raw and calibrated accuracy reported |
| Datasets | SST-5 only; CFIMDB left out |
| Release | The best classifier **built on our final model**, chosen on dev, in its own release tag. GPT-2 stays a reference even if it scores higher. If LoRA wins, the release holds the adapter and head, plus a pointer to the base model's release |
| Post-training | Not on the 124.7M model. SFT and DPO move to [Track 3](Plan.md), Phase 6 |

## After SST-5

The repository pauses here. Small-scale SFT and DPO on the 124.7M model were planned next, but they would mostly teach us about a 124.7M FineWeb-Edu model. Track 3's hard parts are different: a chat template, multi-GPU data loading, and a model large enough for its answers to mean something. Post-training therefore happens only in Track 3, which first runs its SFT and DPO code for a few minutes on a tiny model, to catch cheap bugs before paying for H100 time.

[Track 3 plan](Plan.md) · [Learning progress](Learning-Progress.md) · [Colab guide](../CS336_Colab/README.md)
