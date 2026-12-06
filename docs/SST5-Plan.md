# Plan: SST-5 fine-tuning of the 124.7M models

Take the pretrained 124.7M model, which only knows how to **predict the next token**, and teach it to **read a movie-review sentence and label its sentiment on a five-point scale**. Then measure how well it does on sentences it has never seen. That tells us how much useful knowledge pretraining put into the model.

**Status:** done (December 6, 2026). The [run notebook](../CS336_Colab/FineWebEdu/CS336_FineWebEdu_Llama124M_SST5_Finetuned.ipynb) holds the full run on a Colab T4, the [Colab guide](../CS336_Colab/README.md#sst-5-fine-tuning) the results, and [`fineweb-edu-124m-sst5-v1`](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/releases/tag/fineweb-edu-124m-sst5-v1) the released classifier. A first run's linear probe didn't converge and was changed (below); the [learning log](Learning-Progress.md) has both runs. The plan below is kept as written before the runs, apart from that change and the settings the notebook fixed. The work runs in one new notebook, `CS336_FineWebEdu_Llama124M_SST5_Finetuning.ipynb` in [`CS336_Colab/FineWebEdu/`](../CS336_Colab/FineWebEdu/), designed for a Colab T4 ([layout](#layout)). SST-5 is the last piece of Tracks 1 and 2; after it, the repository pauses until [Track 3](Plan.md).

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

- **Why the last token?** The model is causal, so only the last position has read the whole sentence. Each sentence becomes `<|endoftext|> sentence <|endoftext|>`: the first marks a document start, as in pretraining, and the classifier uses the second. (The earlier code appended `<|endoftext|>` the same way.)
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

**Linear probe.** The model is frozen, so each sentence's hidden state is computed once per model and saved. Each of the 768 features is standardized (mean 0, standard deviation 1, with the training split's statistics) before the head, and the head trains for up to 100 epochs, which take seconds on the saved vectors. The export folds the scaling into the head's weights. (The first run used raw features and 20 epochs, and didn't converge; see the [learning log](Learning-Progress.md).)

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
| Linear probe | 3e-4, 1e-3, 3e-3 | 100 (on saved, standardized hidden states) |
| LoRA (rank 8, alpha 16) | 1e-4, 3e-4, 1e-3 | 5 |
| Full fine-tuning | 1e-5, 3e-5, 1e-4 | 4 |

If the winning rate sits at an end of its grid and beats its neighbour, the next rate beyond it is tried too, up to twice; a tie goes to the rate closest to the middle of the grid. Shared settings: AdamW with weight decay 0.01 on weight matrices, gradient clipping at 1.0, dropout 0.1 before the head, batch size 32, sentences cut at 128 tokens, and a linear warmup over the first 6% of steps followed by a linear decay to zero at the last epoch. After each epoch, dev accuracy is measured and the best epoch's weights are kept. (The earlier code used 3e-5, dropout 0.1 and 128 tokens.)

Two details keep the models comparable. GPT-2's own dropout (0.1 in its attention, residual and embedding layers) is switched off, because our Llama has none, so in both the only dropout is the one before the head. In full fine-tuning, our models' separate next-token head is frozen, since the classifier never uses it: 100.1M parameters train for our models and 124.4M for GPT-2, whose next-token head shares its weights with the input embeddings.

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

Designed for a **Colab T4**, the GPU of Colab's free tier, so readers can repeat it. The T4 has no fast bf16, so the options are fp32, or fp16 with loss scaling (`torch.amp.GradScaler`). fp32 is simpler and fits easily: weights, gradients and AdamW state take about 2 GB of the T4's 15 GB. fp16 uses the T4's tensor cores and may be much faster across ~50 runs. **One full fine-tuning epoch of the final model is timed both ways on the T4, and the faster one is kept** if its dev accuracy after that epoch is within 2 points of fp32's. The measurement is saved to `timing.json`.

### Sessions and readers

- Each run's results are saved to Drive when it finishes, and finished runs are skipped on restart, so a session that ends partway through the grid loses at most one run.
- A **quick mode** for readers: the final model only, 1 seed, one learning rate per method (`QUICK_LRS`), all four methods, in one free Colab session. Until the full run has chosen the rates, `QUICK_LRS` holds the middle of each grid. The full grid is one setting away.

### Honest evaluation and saved results

Every choice is made on **dev**. Test results are read once per chosen model and method, at the end; looking at test while still choosing would make its number optimistic. To avoid retraining, each run computes its test predictions at its best epoch but writes them to a separate `sealed_test/` file. Nothing reads those files until the test section, which opens only the runs that dev chose.

Saved to `CS336_Colab/FineWebEdu/runs/full_v1/sst5/`: dev accuracy per epoch, the chosen learning rate and epoch, test accuracy (mean and spread over seeds), confusion matrices, and all settings and seeds. For zero-shot: the chosen prompt, and accuracy with and without calibration. The [layout](#layout) lists the files.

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
| Release | The best classifier **built on our final model**, chosen on dev, in its own release tag. GPT-2 stays a reference even if it scores higher. If LoRA or the linear probe wins, the release holds the adapters and head, or the head alone, plus a pointer to the base model's release. `scripts/verify_release.py --sst5` recomputes its test accuracy on a CPU |
| Layout | One notebook in `CS336_Colab/FineWebEdu/`, results in `runs/full_v1/sst5/`, next to the inference comparison's `runs/full_v1/inference/` ([layout](#layout)) |
| Post-training | Not on the 124.7M model. SFT and DPO move to [Track 3](Plan.md), Phase 6 |

## Layout

SST-5 evaluates two checkpoints of the `full_v1` run, with GPT-2 as a reference, as the inference comparison does. So it follows that notebook's layout: the notebook sits beside the other FineWeb-Edu notebooks, and its results go next to `runs/full_v1/inference/`.

```text
CS336_Colab/FineWebEdu/
├── CS336_FineWebEdu_Llama124M_SST5_Finetuning.ipynb   # committed with its saved outputs
└── runs/full_v1/sst5/
    ├── summary.csv       # one row per model × method: chosen LR and epoch, dev and test accuracy (mean ± spread)
    ├── results.json      # every run: settings, seed, dev accuracy per epoch, test accuracy, zero-shot prompts
    ├── timing.json       # one T4 epoch in fp32 and in fp16
    ├── accuracy.png      # 3 models × 4 methods, with the spread over seeds
    ├── confusion.png     # confusion matrices of the chosen settings
    └── classifier.json   # model card of the released classifier
```

### Notebook sections

| § | Section | What it does |
| --- | --- | --- |
| 0 | Settings | `SOURCE = 'github'` or `'drive'`; `MODE = 'quick'` (final model, 1 seed) or `'full'` (the whole grid); `PRECISION` |
| 1 | Setup | Download both releases and check them against their checksums; load GPT-2 124M from Hugging Face |
| 2 | SST-5 data | The pinned revision, split sizes, class counts and the majority-class baseline |
| 3 | Classifier | Last-token pooling and the 768 → 5 head; a check that right padding leaves the output unchanged |
| 4 | Precision timing | One full fine-tuning epoch in fp32 and in fp16 with `GradScaler` on the T4, then `PRECISION` is fixed |
| 5 | Zero-shot | Prompt wordings compared on dev; raw and calibrated accuracy |
| 6 | Linear probe | Hidden states computed once per model and saved; the learning-rate grid and seeds |
| 7 | LoRA | The module, a check that it leaves the model unchanged at the start (B = 0), the grid and seeds |
| 8 | Full fine-tuning | The grid and seeds |
| 9 | Test | One test run per chosen model and method; the results table and confusion matrices |
| 10 | Results against the hypotheses | Each hypothesis above, confirmed or not |
| 11 | Export the classifier | The best classifier on the final model, chosen on dev, packaged on Drive for the release |
| 12 | Playground | Classify your own sentences with the released classifier |

Each run's results are cached on Drive under a key that includes the model, method, learning rate, seed and precision (for example `final_lora_lr3e-4_s1_fp16.json`), as the inference notebook keys its results by precision. A rerun skips finished runs. The final model's runs also keep their best weights for the export; once a rate is chosen, the other rates' weights are deleted.

### Release

A new tag, `fineweb-edu-124m-sst5-v1`, separate from the two base-model releases: the classifier's weights (the whole model in FP16, about 250 MB; the adapters and head if LoRA wins; the head alone if the linear probe wins), the tokenizer, the label map, the model card and `SHA256SUMS.txt`. `scripts/verify_release.py --sst5` downloads it, checks the checksums and recomputes the test accuracy in fp32 on a CPU, as `--stage1` does for the validation loss. The model card's accuracy is measured on the GPU, so the check allows one point (22 of 2,210 sentences). Its run time will be measured, not estimated.

## After SST-5

The repository pauses here. Small-scale SFT and DPO on the 124.7M model were planned next, but they would mostly teach us about a 124.7M FineWeb-Edu model. Track 3's hard parts are different: a chat template, multi-GPU data loading, and a model large enough for its answers to mean something. Post-training therefore happens only in Track 3, which first runs its SFT and DPO code for a few minutes on a tiny model, to catch cheap bugs before paying for H100 time.

[Track 3 plan](Plan.md) · [Learning progress](Learning-Progress.md) · [Colab guide](../CS336_Colab/README.md)
