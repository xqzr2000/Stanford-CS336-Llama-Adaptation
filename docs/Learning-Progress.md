# Learning progress

A chronological record of what we built, what we observed, and what we changed. Add each session at the bottom. Use the [plan](Plan.md) for targets, the [runbook](Runbook.md) for commands, and the [Modal journal](cloud-walker-Modal.md) for infrastructure and billing.

## Day 0 · November 13, 2026 · Decide what to train

We chose to combine the shared core of Stanford CS336 and CMU 11-711 in one codebase. The first idea had a small TinyStories baseline and a second model at GPT-2 Small scale. We settled on one **123,489,024-parameter Llama-style model** trained from random weights. The short pilot now produces the first checkpoint for the longer run. GPT-2 Small supplied the approximate parameter target. The architecture uses RoPE, RMSNorm, SwiGLU, grouped-query attention, and tied embeddings.

Our CMU 11-768 project updated adapters on an existing Qwen checkpoint using reinforcement learning. Here, the pretraining objective is to predict the next token in TinyStories. We will look for falling held-out loss and increasingly coherent continuations, then apply a five-class sentiment head to a copy of the pretrained checkpoint and fine-tune it on SST-5.

With one hour per day, we chose to learn the model and training workflow through one end-to-end run. We fit our own byte-level BPE vocabulary using Hugging Face Tokenizers and use PyTorch implementations of AdamW and scaled dot-product attention. Those choices let us focus on model behavior, training, and evaluation. The [plan](Plan.md#course-work-and-adaptations) maps each adaptation to the course work.

## Day 0 · November 13, 2026 · Implement and verify the pipeline

| Check | Observed result |
| --- | --- |
| TinyStories preparation | Fit a 16,384-token byte-level BPE tokenizer on the training split and processed the full pinned files locally. The resulting manifest recorded **533,882,526 training tokens** and **5,391,750 validation tokens**. |
| Model size and training | The full-size model completed two CPU optimizer steps on a small TinyStories slice. It saved after the first step, resumed from disk, and generated text from the resumed checkpoint. This was a functional smoke test. |
| Checkpoint reproducibility | With the small test configuration, the resumed and uninterrupted CPU runs produced identical model weights and validation loss. The test also rejected incompatible settings. |
| Causal attention and padding | The unit tests checked that extending a sequence leaves earlier outputs unchanged and that right padding leaves the classifier output unchanged. |
| SST-5 | Loaded **8,544 training** and **1,101 development** examples from the pinned dataset. A small fixture exercised classifier fine-tuning, the majority baseline, and metrics and checkpoint output. |
| GitHub Actions | All three CPU tests passed and the Modal pretraining CLI loaded. [CI run](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/actions/runs/43489356144) |

**Error and fix.** The first parameter-count test expected 123,487,488. The model reported 123,489,024. Recounting the implemented weights and confirming the count with a real CPU forward and backward pass resolved the mismatch. We corrected the test's expected value.

**What the checks established.** The data pipeline builds a tokenizer and packed token streams, and the trainer can pick up from a saved optimizer and batch-sampling state. The local token counts describe the dataset, while processed tokens in a training log count the tokens the model has seen during optimization. The first H100 pilot, sustained GPU throughput, story coherence, and full SST-5 accuracy are pending.

**Next session.** Prepare the data on Modal, confirm the Volume manifest, then run the first 100-step H100 pilot. Save the step-0 and final held-out loss and check that the checkpoint is visible from a fresh CLI session. [Runbook](Runbook.md)

## Day 0 · November 13, 2026 · Review before spending on Modal

A read-through of the code before the first GPU job found no crash-level errors and four cost risks. All four are changed in code. None of the changes has run on Modal yet.

| Risk | Change |
| --- | --- |
| A stuck job could bill an H100 for 24 hours, because the runtime limit is checked only after a completed step. | The function timeout is 6 hours and one invocation accepts at most 330 minutes. A stall guard fails the job after 15 minutes without a completed step or checkpoint. |
| Throughput and training loss were only in the logs, which the Starter plan keeps for one day. | Each `metrics-*.json` now records training loss, `train_tokens_per_second`, and validation and save time. |
| The default batch ran 8 sequences per pass with 8 accumulation passes, which uses a small part of the H100 per pass. | The default is 64 sequences in one pass, the same 16,384 tokens per step. Validation now covers 512 windows. |
| The schedule length is stored in the checkpoint, so a pilot inside the main run fixes it before throughput is known. | The pilot uses its own run ID. The main run starts after the schedule is chosen from the [cost estimate](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/blob/75bc2dc/docs/Plan.md#cost-estimate). |

The trainer also reads the token files into memory, so random batch windows do not depend on Volume read speed.

**Still open.** The stall guard, the CUDA image, and H100 throughput are untested until the pilot. The cost table uses assumed throughput.

## Day 0 · November 13, 2026 · Switch pretraining data to FineWeb-Edu

We replaced TinyStories with the pinned `sample/10BT` subset of FineWeb-Edu, a set of educational web pages filtered from Common Crawl. The local checks recorded above used TinyStories and no longer describe the prepared data.

| Decision | Reason |
| --- | --- |
| Train on shards 000–002, about 2.5B tokens, and validate on the first 5M tokens of shard 013. | Three shards give about one pass at roughly 20 tokens per parameter. FineWeb-Edu has no validation split, so a shard that training never reads serves as one. |
| Download one shard at a time to local disk and delete it after encoding. | The Volume keeps only the 5 GB of token streams. |
| Keep the 16,384-entry vocabulary and 256-token context. | The parameter count stays at 123,489,024 and the earlier tests and estimates still apply. Both are small for web text: a larger vocabulary compresses it better and a longer context keeps more of each page. |
| Raise the default schedule to 150,000 steps and the checkpoint interval to 2,000. Raise pretraining memory to 24 GiB. | The schedule matches the prepared data. The interval keeps checkpoints to 75 over the run. The trainer holds the training tokens in memory. |
| Use educational prompts for sampling. | Story prompts no longer match the training data. |

**What to expect.** Web text is harder to model than TinyStories, so validation loss will stay higher and samples will be less coherent at the same size. SST-5 may benefit, because web text covers more opinions and reviews than children's stories.

**Still open.** The FineWeb-Edu revision is pinned from the Hugging Face file listing, and the real download and tokenization have not run yet. The CPU tests cover Parquet reading, the validation cap, shard cleanup, and the manifest checks on a small synthetic dataset. FineWeb-Edu contains near-duplicate pages across crawls, so some validation documents may resemble training documents.

## Day 0 · November 14, 2026 · Colab companion notebook

The walkthrough notebook moved into the repo at `notebooks/` and now covers everything except H100 pretraining. It clones the repo at a chosen revision, `main` by default, and calls the same functions Modal runs.

| Chapter | What it runs |
| --- | --- |
| 1 · From token IDs to logits | The model checked against the math for RMSNorm, RoPE, grouped-query attention, SwiGLU, and the loss. |
| 2 · FineWeb-Edu on a slice | `prepare_data` on the first 2,000 documents of the pinned shards, with a 4,096-entry tokenizer. |
| 3 · Training, small and large | The learning-rate schedule, `pretrain_model` on the slice with a small model including a resume, and the H100 run's metrics and cost. |
| 4 · Host the final model | The exported weights, the project's sampling settings, and validation loss recomputed on the T4. |
| 5 · SST-5 on the T4 | Fine-tuning a copy of the final model, or of the chapter-3 model in practice mode. |

| Change | Reason |
| --- | --- |
| `precision` uses BF16 autocast only on GPUs with compute capability 8.0 or higher. | The T4 has no native BF16, so the repo now runs in FP32 there. The H100 path is unchanged. |
| `load_for_eval` checks the tokenizer hash directly. | It no longer needs `train.bin` and the manifest, which Colab doesn't have. |
| New `export` Modal job writes a `colab` folder with FP16 weights. | The weights take about 247 MB instead of the 1.48 GB checkpoint, which also holds AdamW state. |
| SST-5 is planned on Colab's T4. | The job is small, and the Modal `sentiment` job stays as a fallback. |

**Checked.** The whole notebook ran on CPU against this branch with a real full-size checkpoint and its export, synthetic Parquet shards in place of the Hugging Face download, and small synthetic SST-5 files. The practice model's validation loss fell from 8.33 to 5.31 over 300 steps, with a stop and resume at step 150.

**Still open.** Streaming the slice from Hugging Face, the T4 itself, Drive mounting, and downloading the real SST-5 files have not run yet.

## Day 0 · November 14, 2026 · CS336_Colab track for TinyStories

We added `CS336_Colab/`, a Colab track that follows the original CS336 Assignment 1: a 22.7M-parameter Transformer trained on TinyStories on a T4, with its own tokenizer, model, and AdamW in one notebook. It follows the layout of `Mario_Colab` in Mario_Ops: the notebook, a README, and the trained model committed after training.

| Decision | Reason |
| --- | --- |
| Sweep the peak learning rate on the 40m profile (3e-4, 1e-3, 3e-3), then train the full profile at the best rate. | The learning rate matters most for the handout's 2.00 and 1.45 references, and each 40m run is short on a T4. |
| Keep hand-written attention and add a `FAST_ATTENTION` switch with an equivalence check. | Writing attention is part of the assignment. The fused kernel avoids storing the 256 × 256 score matrices, the slowest part on a T4. |
| Save every 1,000 iterations on the full run instead of 250. | A full checkpoint is about 272 MB, and writing one to Drive takes several seconds. |
| Export FP16 weights with the tokenizer, about 46 MB. | The model fits in git under GitHub's 50 MB warning, and `GENERATE_FROM = "github"` can load it without Drive. |
| Score the whole validation split when a run finishes. | The sampled windows during training are for comparing checkpoints. The final number covers every validation token. |
| Allow `*.pt` in `CS336_Colab/`. | `.gitignore` excludes `*.pt` everywhere else. |

**Checked.** Every mode ran end to end on CPU with a scaled-down model and a small stand-in corpus: a sweep including a deliberately divergent rate, a rerun that skipped finished and diverged rates, a full run paused at iteration 20 and resumed with fast attention, generation from Drive and from GitHub, and packaging. A full-size FP16 export measured 45.7 MB.

**Still open.** The T4 itself, Drive, the TinyStories download, and the real throughput have not run yet.

## November 17–18, 2026 · Completed the TinyStories run and published the model

We ran a two-round learning-rate sweep on a Colab T4. Each run processed 40.96M tokens. Of the five rates we tried (`3e-4`, `1e-3`, `3e-3`, `5e-3`, `7e-3`), `3e-3` gave the lowest full-split validation loss, **1.6544**. We started the full run from random weights with that peak rate and a schedule sized for 40,000 steps.

The sweep's frequent checkpoints took up about 10 GB in Drive. For the full run, we switched to hourly saves with two retained checkpoints. The notebook resumes from the newest readable checkpoint and can fall back to the previous one. It also reuses the saved BPE tokenizer and encoded token files, so reopening Colab with the same run settings skips data preparation and the sweep.

The full run processed **327.68M tokens** and reached **1.4466** on the fixed 512-window validation sample and **1.4099** on the full split, for a perplexity of **4.10**. In the saved blue-kite comparison, the sweep sample drifts between characters while the full-run sample keeps the robot and the girl in a story with a clear problem and resolution. [Trained notebook, Section 12](../CS336_Colab/TinyStories/CS336_TinyStories_Trained.ipynb).

We committed the [metrics](../CS336_Colab/TinyStories/runs/metrics.json) and [learning curves](../CS336_Colab/TinyStories/runs/learning_curves.png) and published the FP16 export as [`model.pt` on the `tinystories-v1` release](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/releases/tag/tinystories-v1). The export includes the tokenizer and model configuration for CPU generation.

## November 19–22, 2026 · Track 2 Stage 1 on Colab, and a new plan for Modal

**Track 2 moved to Colab.** The LR sweep (4 rates × 400 steps on an L4) picked a peak rate of `2e-3`: 4.220 at step 400, while `3e-3` spiked as warmup ended. The full run then trained on Colab instead of a Modal H100. It saves a checkpoint to Drive every hour, resumes on any GPU, and the compute units come with the Google AI Pro subscription. Colab never assigned an A100, so it ran on an L4: about as cheap per token, but 3–4 times slower.

**Stage 1 is done.** 2.5B tokens at `2e-3`, then a 0.5B-token linear decay branched from the step-4,768 checkpoint, gave a validation loss of **3.136** (full split **3.126**) in 20.9 hours. Stage 2 continues the main run to 10B tokens. [Results](../CS336_Colab/README.md#fineweb-edu).

| Decision | Reason |
| --- | --- |
| Sample training windows without replacement, from a seeded order per epoch. | Over one pass of the data, sampling with replacement leaves about a third of the tokens unseen. |
| Keep a permanent pre-decay checkpoint and branch the 2.5B model's decay from it. | The main run continues at a constant rate, so the decay never touches it. |
| Plan Track 3 as a GPT-2 XL-class model with a modern recipe on Modal 8×H100. | Reaching GPT-2 XL's CORE takes about USD 100–200 this way, against USD 1,000–1,400 for a classic 30B-token reproduction. See the [plan](Plan.md). |
| Delete the old 124M Modal code (`llama_lab/`, `modal_app.py`, its tests, the walkthrough notebook) and its CI. | Track 2 doesn't use it. Track 3 needs a new multi-GPU trainer, written phase by phase. Git history keeps the old code. |
| Keep SST-5 fine-tuning and post-training for the 124M model on Colab, after Stage 2. | They're small jobs at this size and fit the same notebook workflow. |

**What we learned.** The decay matters as much as the length of the run. On the same batches at step 5,000, the decaying branch was 0.027 nats ahead of the run still at `2e-3`, and it gained 0.138 nats over the whole decay. A WSD schedule gets a finished model at any point of the run for the price of a short decay.

**Next.** Finish Stage 2 on the L4, in sessions of about 10 hours. Start Track 3 Phase 1 (tokenizer and data) when the plan is merged.

## November 23–28, 2026 · Track 2 Stage 2 to 10B tokens, and the model release

**Stage 2 is done.** The main run continued from the step-4,768 checkpoint at `2e-3` to 8.0B tokens, then decayed linearly to zero over the last 2.0B. The final model reached a validation loss of **2.994** on the 512 fixed windows and **2.984** on the full split (perplexity 19.8), against 3.126 for the Stage 1 model. Stage 2 took about 53 hours of L4 training in sessions of about 10 hours, at a median of 39,153 tokens/s; the whole run took 73.9 hours. There were no rollbacks and no clipped steps in Stage 2. [Results](../CS336_Colab/README.md#stage-2-to-10b-tokens).

| Decision | Reason |
| --- | --- |
| Commit the Stage 2 notebook with its code and outputs exactly as they ran, and fix only its text. | Its text came from an older copy of the notebook: an A100 title, an outdated README link and a link to the deleted walkthrough notebook. The outputs are the record, so they stay untouched. |
| Release only the final model, with its tokenizer, model card, tokenized validation split and checksums. | That's what someone needs to use the model and check its reported loss. The Stage 1 model and mid-run checkpoints stay on Drive for the inference comparison. |
| Add `scripts/verify_release.py`, which downloads the release and recomputes the validation loss on a CPU. | Anyone can check the headline number without a GPU, Colab or Drive. Before the release, the released files gave **2.9934** on the 512 windows, against 2.9936 logged in training. |
| Keep two mid-run checkpoints, steps 8,564 and 11,539, by hand. | The training notebook replaces its rolling checkpoint every hour, so intermediate steps survive only if copied. |
| License the code and weights under MIT. | The project is meant to be read and repeated. FineWeb-Edu's ODC-By attribution goes with the release. |

**What we learned.** A long stable phase without a decay doesn't produce a good model by itself. After 8.0B tokens at `2e-3`, the main run (3.157) was still worse than the Stage 1 model (3.136), which had seen 3.0B tokens and then decayed. The stable phase lowered validation loss by 0.118 over 5.5B tokens, and by only 0.008 over its last billion; the 2.0B-token decay then lowered it by 0.163. The stable phase still mattered: the decay from 8.0B tokens ended 0.142 nats below the decay from 2.5B. The tokens are banked during the stable phase, and the decay cashes them in.

**Next.** An inference notebook that loads the pre-decay checkpoint, the two mid-run checkpoints, the Stage 1 model and the final model, and compares their validation loss and completions side by side.

## November 26 – December 2, 2026 · Checkpoint comparison, GPT-2 124M as a reference, and the Stage 1 release

**The comparison is done.** An [inference notebook](../CS336_Colab/FineWebEdu/CS336_FineWebEdu_Llama124M_Inference_Comparison.ipynb) ran the same tests on six checkpoints from the run (pre-decay, the Stage 1 model, steps 8,564, 11,539 and 18,993, and the final model) and on OpenAI's GPT-2 124M: validation loss, all 10,042 HellaSwag validation examples, 30 factual probes, and 16 prompts with greedy and sampled decoding. The final model scored **31.19%** on HellaSwag, against **29.65%** for GPT-2 124M measured with the same code. [Results](../CS336_Colab/README.md#checkpoint-comparison).

| Decision | Reason |
| --- | --- |
| Add OpenAI's GPT-2 124M as an outside reference, with its own tokenizer, and skip its validation loss and rep-4. | It's the model build-nanogpt compares its 124M runs against. Its HellaSwag score also checks the scoring code: 29.65% here against build-nanogpt's 29.55%. Validation loss and rep-4 count tokens, so they can't be compared across tokenizers. |
| Release the Stage 1 model in its own tag, `fineweb-edu-124m-stage1-v1`, and add `--stage1` to `scripts/verify_release.py`. | Readers can compare two released models without my Drive. A separate tag leaves the `fineweb-edu-124m-v1` checksums untouched. On a CPU, the Stage 1 files gave **3.1358** against 3.1359 logged. |
| Cache each model's results on Drive under a key that includes the precision. | Rerunning with a new model costs only that model. A T4 runs fp16, not the L4's bf16, so it gets a new key and a full rerun instead of mixing precisions in one table. |
| Make the KV-cache check's tolerance relative to the largest logit. | GPT-2's check differed by 0.5, exactly one bf16 rounding step at its logit size, about ten times ours. Its cached generation was normal, so the absolute tolerance was the problem, not the cache. |
| Load HellaSwag from Hugging Face (`Rowan/hellaswag`). | The raw GitHub file build-nanogpt downloads returned 404. |

**Observed.** A stray comma at the start of every line in one copy of the notebook came from saving it in a browser-based Jupyter (Pyodide), which joined the stored output lines with commas. The model and the notebook's code weren't involved.

**Checked on a T4.** Run from the two releases on a Colab T4, in fp16, the notebook took 26 minutes for the tests and gave 512-window losses of 3.1358 and 2.9934, within 0.0002 of the training log, and HellaSwag within 0.1 points of the L4 run. A cold run on the L4 with no cached results also reproduced every number and all 448 generated texts of the first run exactly.

**What we learned.** Validation loss and a downstream benchmark don't rank checkpoints the same way. The Stage 1 model, decayed after 3.0B tokens, has a lower validation loss than step 11,539 at 6.05B tokens (3.126 vs 3.167 on the full split), but step 11,539 scores higher on HellaSwag (29.47% vs 28.62%). Small differences need a noise floor: steps 18,993 and 19,073, 80 steps apart, differ by 0.12 points on HellaSwag, and one HellaSwag run has a standard error of about ±0.46 points.

**Next.** SST-5 fine-tuning and small-scale post-training of the 124M model on Colab.

## December 4, 2026 · Plan SST-5, and move post-training to Track 3

**Goal.** Plan the last piece of Tracks 1 and 2 before writing any code: fine-tuning the 124.7M models on SST-5, five-class sentiment of movie-review sentences. The [SST-5 plan](SST5-Plan.md) has the methods, settings and hypotheses.

| Decision | Reason |
| --- | --- |
| Fine-tune the Stage 1 model, the final model and OpenAI's GPT-2 124M. | The two released models continue the checkpoint comparison, and anyone can download them. GPT-2 stays the outside reference, as in the inference comparison. |
| Run zero-shot prompting, a linear probe, LoRA and full fine-tuning. | CMU 11-711's assignment uses zero-shot, LoRA and full fine-tuning. The linear probe adds a measure of how much sentiment the frozen hidden states already hold. |
| Pick each model's learning rate from a small grid on dev, then run 3 seeds and test once. | The comparison is between models, so none should lose because a rate was tuned for another. With 2,210 test sentences one run's accuracy has a standard error of about ±1 point, and seeds can move fine-tuning by more. |
| Design for a Colab T4, and time one epoch in fp32 and in fp16 with `GradScaler` before choosing. | Most readers can't get an L4. fp32 is simpler and fits in about 2 GB; fp16 may be much faster across about 50 runs. |
| SST-5 only; CFIMDB left out. | One dataset done carefully, before the pause. |
| Release the best classifier built on the final model, chosen on dev. | The release should show this project's model. GPT-2 stays a reference even if it scores higher. |
| One notebook in `CS336_Colab/FineWebEdu/`, results in `runs/full_v1/sst5/`, a playground at the end, and a separate release tag checked by `scripts/verify_release.py --sst5`. | SST-5 evaluates `full_v1` checkpoints with GPT-2 as a reference, as the inference comparison does, so it follows that notebook's layout. The script lets anyone check the classifier's test accuracy on a CPU. |
| Drop small-scale SFT and DPO on the 124.7M model; post-training moves to Track 3, Phase 6. | At 124.7M the lessons are mostly specific to that model. Track 3's hard parts differ: a chat template, multi-GPU data, and a model large enough for its answers to mean something. Track 3 runs its SFT and DPO code on a tiny model first, before paying for H100 time. |

**Hypothesis worth recording before the runs.** GPT-2 124M may beat our models on SST-5, although the final model scored higher on HellaSwag. FineWeb-Edu is filtered for educational text, which likely removes much review-style writing, and GPT-2's WebText probably holds more of it.

**Next.** Build the SST-5 notebook in `CS336_Colab/FineWebEdu/`: data loading from the pinned revision, the classifier head, and the fp32 and fp16 timing on a T4. After SST-5, the repository pauses until Track 3.

## December 4, 2026 · Build the SST-5 notebook

**Goal and setup.** Build [`CS336_FineWebEdu_Llama124M_SST5_Finetuning.ipynb`](../CS336_Colab/FineWebEdu/CS336_FineWebEdu_Llama124M_SST5_Finetuning.ipynb) to the [plan](SST5-Plan.md), and add `--sst5` to `scripts/verify_release.py` for the classifier's future release. Nothing has run on a GPU yet.

| Decision | Reason |
| --- | --- |
| Compute each run's test predictions at its best epoch, but write them to a separate `sealed_test/` file that only Section 9 opens, for the runs dev chose. | Test is read only for chosen settings, without retraining anything or keeping every run's weights. |
| Linear warmup over the first 6% of steps, then linear decay to zero; AdamW weight decay 0.01 on weight matrices. | The usual fine-tuning schedule. The plan didn't fix one, and the same schedule for every model keeps the comparison fair. |
| Switch off GPT-2's internal dropout, and freeze our models' unused next-token head in full fine-tuning. | Our Llama has no dropout, so both now have only the dropout before the head. The head would get no gradient anyway; freezing it makes the trainable count honest (100.1M). |
| Extend the grid only if the edge rate beats its neighbour; break ties toward the middle of the grid. | In a first check, ties at an edge triggered extensions that changed nothing. |
| Put `<\|endoftext\|>` before each sentence as well as after it. | Pretraining documents start after `<\|endoftext\|>`, as the inference notebook's prompts do. |
| Keep only the chosen rate's weights for the final model; delete the rest. | A full fine-tuning run's weights take 0.2 GB of Drive. |

**Checked on a CPU.** The whole notebook ran end to end in both modes with the real released Stage 1 and final models, a small random GPT-2 with our tokenizer standing in for OpenAI's (Hugging Face isn't reachable from the build machine), and stand-in SST-5 files of the right sizes, of which 64/32/32 sentences were used. Right padding left the pooled hidden states unchanged (relative difference under 1e-6). LoRA left the models exactly unchanged at the start and changed them once B was nonzero. A rerun read every finished run from the cache. Exports of all three kinds (full fine-tuning, LoRA, linear probe) reloaded with `weights_only=True` and matched the training run's test predictions, and `verify_release.py --sst5` reproduced each one's accuracy. These numbers come from tiny stand-in data and say nothing about SST-5.

**Still open.** The T4 itself (fp16 with `GradScaler`, fused AdamW, the timing comparison), the real SST-5 download, OpenAI's GPT-2 weights, and the run time.

**Next.** Run the notebook on a Colab T4 in `'full'` mode, then fill in the results and the discussion.

## December 6, 2026 · First SST-5 run on a T4, and a probe that didn't converge

**Goal and setup.** The first full run of the [SST-5 notebook](../CS336_Colab/FineWebEdu/CS336_FineWebEdu_Llama124M_SST5_Finetuning.ipynb) on a Colab T4: three models, four methods, the learning-rate grids and 3 seeds. The notebook ran unchanged from the repository, without errors.

**What worked.** The padding and LoRA checks passed on the real models. fp16 with `GradScaler` ran 2.35× as fast as fp32 (29 s vs 68 s per full fine-tuning epoch of the final model, 3.2 vs 3.6 GiB peak memory), and dev accuracy after that epoch differed by 0.4 points, so every run used fp16. Training took about 81 minutes in all. Every LoRA and full fine-tuning rate was chosen from inside its grid after the extensions, and the exported classifier reproduced its training run's test predictions exactly.

**The problem: the linear probe didn't converge.** The probe trained on the raw hidden states. For the final model and GPT-2, the rate grid had to extend to 1e-1 and the best epoch was the last or nearly the last of 20 (17–20; all three GPT-2 seeds: 20), and at the high rates the training loss rose early, to 2.77 at epoch 4 for GPT-2 at 3e-2: above ln 5 ≈ 1.61, the loss of predicting all five labels equally. Dev accuracy rose only as the learning rate decayed. The hidden states' 768 dimensions differ widely in scale, so no single learning rate suits them all. This run's probe test accuracies (43.0%, 44.4% and 44.1% for Stage 1, final and GPT-2) therefore understate what the frozen hidden states hold.

**Change.** The probe now standardizes each feature with the training split's mean and standard deviation, trains for up to 100 epochs, and uses the grid 3e-4, 1e-3, 3e-3. The export folds the scaling into the head. A probe-only setting in the run records invalidates the old probe runs and nothing else, so a rerun on the T4 retrains only the probe and reads every other run from the cache.

**Why changing it now is still fair.** The change is based on the training loss and the position of the best epoch, which are training diagnostics, not on test accuracy. The test results of the other methods were seen, but they don't change: their runs are reused as they are. The first run's probe numbers are recorded here so the change stays visible.

**Next.** Rerun on the T4, then commit the results files from Drive, the run notebook with its outputs, and the write-up.

## December 6, 2026 · SST-5 results, and the repository pauses

**Goal and setup.** Rerun the [SST-5 notebook](../CS336_Colab/FineWebEdu/CS336_FineWebEdu_Llama124M_SST5_Finetuning.ipynb) on a Colab T4 with the standardized linear probe, then record the results. The [run notebook](../CS336_Colab/FineWebEdu/CS336_FineWebEdu_Llama124M_SST5_Finetuned.ipynb) keeps every output; the result files are in [`runs/full_v1/sst5/`](../CS336_Colab/FineWebEdu/runs/full_v1/sst5/).

**The run.** 52 training runs and 87 minutes of training in fp16 (2.41× as fast as fp32; dev accuracy after one epoch within 0.4 points). The results folder on Drive was deleted first, so this run retrained every method from scratch, and it reproduced the first run's numbers exactly for every method that hadn't changed: the same dev accuracies, chosen rates and test accuracies. The probe now converges: its training loss falls smoothly and the best epochs sit mid-run (32–96 of 100).

| SST-5 test accuracy | Stage 1 (3B tokens) | Final (10B tokens) | GPT-2 124M |
| --- | ---: | ---: | ---: |
| Zero-shot (raw / calibrated) | 24.6% / 29.2% | 27.1% / 26.7% | 33.3% / 36.3% |
| Linear probe | 42.9% ± 0.6 | 46.2% ± 0.9 | 46.7% ± 0.3 |
| LoRA | 50.3% ± 0.4 | 50.8% ± 1.2 | 50.2% ± 1.9 |
| Full fine-tuning | 51.2% ± 1.3 | 52.2% ± 1.3 | 52.2% ± 1.0 |

**What I learned.**
- **Fine-tuning hides pretraining differences that the frozen features show.** The final model's probe is 3.3 points above Stage 1's; after LoRA or full fine-tuning, the gap is within the seeds' spread.
- **A model can win one benchmark and lose another.** The final model beats GPT-2 124M on HellaSwag but trails it by 6 points or more at zero-shot SST-5, and the two tie once fine-tuned.
- **LoRA is nearly as good at 0.2% of the parameters**, within 1–2 points of full fine-tuning.
- **A linear probe needs standardized features.** Without them, the first run's probe was undertrained, and that would have overstated how much fine-tuning adds.
- **Choosing on dev means living with the choice.** Dev picked LoRA (mean dev 50.0% against 49.7%), while full fine-tuning scored higher on test; the two are within noise, and the release keeps the dev choice.

**Released.** [`fineweb-edu-124m-sst5-v1`](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/releases/tag/fineweb-edu-124m-sst5-v1): LoRA on the final model, seed 2, 51.6% test accuracy, 0.5 MiB of adapters and head on top of the final model's release. `verify_release.py --sst5` checks it on a CPU; that check on the published files is still to be run.

**Next.** Tracks 1 and 2 are complete, and the repository pauses here. Track 3 comes next, with post-training on its larger model.

## December 6, 2026 · SST-5 release checked, and Track 3 paused

**The release check.** `scripts/verify_release.py --sst5` downloaded the published [`fineweb-edu-124m-sst5-v1`](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/releases/tag/fineweb-edu-124m-sst5-v1) release and the final model it builds on, matched all four checksums, loaded both with `weights_only=True`, and recomputed the SST-5 test accuracy in fp32 on a CPU: **51.58%** in 118 s, the same as the model card's 51.58% measured in fp16 on the T4 (a difference of 0 sentences). All three FineWeb-Edu releases now have a CPU check that reproduces their headline number.

**The decision: Track 3 is paused before its first paid run.** Track 3 was planned as a ~1–1.4B model trained to GPT-2 XL's CORE score on one Modal 8×H100 node, at USD 180–290 across gated phases.

| Question | Answer |
| --- | --- |
| Why pause? | Money and time. GPT-2 XL's score was a learning milestone, not a model I need. At this budget the result would be a ~1.4B model far weaker than open models of its size (SmolLM2-1.7B saw about a thousand times more tokens), and I can't justify that cost for what the run would teach me now. |
| Where does the budget go? | To [SmolOCR](https://github.com/xqzr2000/Russells_SmolOCR), a document-OCR vision-language model built on the pretrained SmolLM2-1.7B. It needs both the money and a strong pretrained backbone. |
| What does pausing lose? | Writing multi-GPU training, the Muon optimizer and CORE evaluation. Neither the completed tracks nor SmolOCR teach them. |
| Is it dropped? | No. The [plan](Plan.md), [runbook](Runbook.md) and [Modal journal](cloud-walker-Modal.md) are kept as written, ready if the budget allows it later. |

**What changed in the repository.** The README now leads with the two completed tracks; Track 3 is a short "paused" section, and the background on GPT-2 XL and today's small models moved into the plan. The plan, runbook and Modal journal say paused.

**Next.** None in this repository: it is complete at this scope.

## December 6, 2026 · Track 3 research notes: ApexLM

**Goal.** Track 3 stays paused for cost. While it is, outside work that could change the plan goes into a new [research notes](Track3-Research.md) page, as proposals inside the same USD 180–290 budget. `Plan.md` is unchanged except for a link.

**First entry: ApexLM.** On [PreTrainBench](https://pretrainbench.org/), Gemini 4 Neon was given 16 H100s for 24 hours and built ApexLM: a 5.38B-parameter MoE with 1.06B active, trained on about 34.5B tokens, with a write-up of its 25 experiments. Its training stages used about 283 GPU-hours, roughly 6–12 times the planned full run.

**What we learned.** A result from another project means little until it is checked against the reference the plan builds on. Compared with nanochat's own experiment log, most of ApexLM's findings were either already in the plan (ReLU², QK-norm, Muon with AdamW, a form of value residual) or measured negative at GPT-2 scale (MoE, multi-token prediction, document-masked attention). The one that stands out is data: ApexLM built its mix around ClimbMix, and ClimbMix was nanochat's largest single speed-up (27% less time to GPT-2). Both projects also had results that reversed after the learning-rate decay or at equal wall-clock time, so the notes ask that variants be compared that way.

**Proposals.** ClimbMix as the default data; one optional test of a per-head attention gate; a causality test, a throughput check and atomic checkpoint writes in the Phase 2 and 3 gates. The ClimbMix saving could bring the full-run estimate from USD 100–200 to roughly USD 75–155. That is an estimate, not a measurement.

**Next.** Add entries as useful findings come up. Apply the accepted proposals to the plan if Track 3 resumes.

## December 19, 2026 · Track 3 restarted, and the decisions that fix its data

**Why now.** On December 18, Anthropic [announced](https://www.anthropic.com/news/expanding-safeguards-ai-research) that, starting with its next Opus model, Claude will block requests about LLM pretraining data, tokenizers, model architectures, optimizers and scaling, at all model sizes. No date was given. In Anthropic's apps, blocked requests are meant to fall back to an earlier model, but the announcement doesn't say which model or for how long. Track 3 is exactly this work, and its later phases are where I'd need the most help. So I postponed SmolOCR and moved its USD 300 to Track 3, to build all of it while the help is available.

**The decisions.**

| Question | Decision | Why |
| --- | --- | --- |
| Budget and scope | USD 300 for the whole plan, Phases 0–6, each still behind its cap and gate | Stopping at a smoke test would leave the hardest part, the full run, for a time when help may be gone |
| Pretraining data | NVIDIA ClimbMix, from nanochat's repack | nanochat's largest single speed-up: depth 24 instead of 26, and 2 h 1 min instead of 2 h 46 min to GPT-2's CORE |
| Data licence | Track 3's weights under CC BY-NC 4.0; code stays MIT | NVIDIA licenses ClimbMix CC BY-NC 4.0, for research and development. The repack is tagged MIT, but that can't change NVIDIA's terms. FineWeb-Edu (ODC-By) was the alternative, at the cost of a slower, more expensive run |
| Tokenizer | 32,768-entry byte-level BPE trained on ClimbMix, with nanochat's nine special tokens reserved | The vocabulary size the research notes kept; the special tokens let Phase 6 render conversations the way nanochat does |
| Research-note proposals | Accepted: the three engineering gates, the fair-comparison rule, and the head-gate A/B in the Phase 4 rehearsal | Each gate guards against a bug that would cost money on 8×H100; the A/B fits in the rehearsal's cap |
| Working without Claude | Data prepared first (Modal CPUs, within the monthly credit); then code for every other phase written and tested before the first GPU run; a full runbook, a troubleshooting guide and a code walkthrough | If the help stops partway, what is left is running and fixing, which these documents cover |
| Workflow | This plan update first, then one pull request per phase | Small enough to review |

**Prices.** Modal's H100 is now about USD 4.29 an hour, up from USD 3.95 in November, so an 8×H100 node costs about USD 38 an hour with CPU and memory. With ClimbMix, the full run is estimated at 2.2–4.4 hours, USD 85–170, and the whole plan at USD 180–265. That is an estimate until the pilot measures it.

**What we learned.** A dataset's speed-up has to be checked against its licence before it is adopted: the research notes compared ClimbMix with FineWeb-Edu on speed and cost, but not on terms. Also, CORE varies between identical runs. nanochat's seven ClimbMix depth-24 runs scored 0.251–0.268 around a mean of 0.257, so one run aimed at 0.2565 can land on either side, and the budget allows only one.

**Next.** The Phase 1 and Phase 2 code: the ClimbMix download and tokenizer, then the trainer, each in its own pull request with its runbook section.

## December 19, 2026 · How Track 3 is built: one package, one walkthrough notebook

**Decisions, made after the restart.**

| Question | Decision |
| --- | --- |
| Walkthrough | A runnable Colab notebook, [`notebooks/Track3_Walkthrough.ipynb`](../notebooks/Track3_Walkthrough.ipynb), replaces the planned markdown code walkthrough. It runs each piece at tiny scale on a T4, with the explanation beside it |
| When it is written | It grows with each phase: every phase's pull request adds its section, so it is useful even if help stops partway |
| Where the code lives | Once, in the `track3/` package with tests in `tests/`. The notebook clones the repository and imports it, the pattern the first Colab companion notebook used on November 14 |
| How we work | Claude writes each phase's code, tests, notebook section and runbook section; I review, run the notebook section on Colab and ask before merging |
| SmolOCR | Postponed until Track 3 is done. The README and plan end with one pointer to it: pretraining a ~1B model here, then adapting SmolLM2-1.7B into an OCR model there, makes one journey |
| Modal | The workspace from CMU 11-768 is ready, with the Starter plan's monthly USD 30 credit, which covers Phase 1 |

**Next.** Phase 1: the ClimbMix download, the tokenizer and the tokenized data, with the first notebook section.

## December 19, 2026 · Phase 1 code: ClimbMix to token files

**Goal.** Write and test the data pipeline before spending anything: download ClimbMix, train the tokenizer, tokenize, and verify, as one Modal job ([`track3/modal_data.py`](../track3/modal_data.py)) built from four plain functions ([`track3/pipeline.py`](../track3/pipeline.py)) that the tests and the [walkthrough notebook](../notebooks/Track3_Walkthrough.ipynb) also call.

**Choices made while writing it.**

| Choice | Why |
| --- | --- |
| Special tokens at IDs 32,759–32,767, kept out of the Hugging Face tokenizer | nanochat's layout. Registered special tokens would be matched inside raw text, so a web page containing `<|assistant_start|>` would forge a chat turn; ordinary text now always encodes as ordinary text |
| Validation on `shard_06542`, never trained on (not even by the tokenizer) | nanochat's validation shard, so our bits per byte can be compared with its numbers |
| 190 training shards | About 54M tokens per shard, so about 10.3B tokens: nanochat needed about 7B at depth 24, which leaves room for a longer run |
| Downloads checked against Hugging Face's SHA-256 | The Hub reports each file's checksum before the download; a mismatch is retried, never kept |
| Atomic writes everywhere | A file appears under its final name only when complete, so a crash or retry never leaves a half-file (an ApexLM bug, in the research notes) |
| The manifest is written only if verification passes | Size, SHA-256, one `<|bos|>` per document and token IDs inside the vocabulary are all re-checked first |

**Observed.** 21 CPU tests: 20 run in about 3 seconds on a synthetic dataset, and one, run with `TRACK3_NETWORK=1`, downloads a real shard and checks its checksum. Run locally on real data (shard 0 for training, shard 6542 for validation), the pipeline trained a 32,768-entry tokenizer on 200M characters in 30 s on two CPU cores, tokenized each shard in about 55 s (4 MB of text per second), and passed every manifest check. Results: 53,995,644 tokens from 86,016 documents in shard 0, 54,108,192 from 84,992 in shard 6542, and 4.70 and 4.67 bytes per token. The walkthrough notebook's section 1 ran top to bottom in about 2 minutes. Its corruption test, one flipped byte in a 108 MB file, was caught by the SHA-256 check.

**What we learned.** A tokenizer's special tokens are a security boundary, not just bookkeeping: if text can produce them, the training data can contain fake chat turns. And bytes per token is the number that turns "10B tokens" into an amount of text: at about 4.7 bytes per token, 10.3B tokens are about 48 GB of text.

**Next.** Review and merge; run notebook section 1 on Colab; then run Phase 1 on Modal ([runbook](Runbook.md#phase-1--data)) while the trainer is written.

## December 19, 2026 · Phase 1 on Modal: 10.24B tokens, USD 0.85

**Goal.** Run Phase 1 for real, after a small test run that checked the parts the local tests couldn't: the image, the Volume, and the code reaching the containers.

**Observed.** Every check in the [runbook](Runbook.md#phase-1--data) passed. 190 training shards gave **10,236,009,374 tokens** from 16,076,800 documents (20.47 GB), and the validation shard 54,051,546 tokens from 84,992 documents. The tokenizer learned from 2B characters in 86 s. The whole run took about 8 minutes and, with the small test, cost USD 0.85 ([Modal journal](cloud-walker-Modal.md)).

**Reproducibility.** The tokenizer, its metadata and the manifest are now in [`track3/assets/`](../track3/assets). Tokenizing the validation shard again, outside Modal, with the committed tokenizer gives Modal's file byte for byte (SHA-256 `08b8ad83…`). A network test and the notebook's section 1.9 check this. The small test run had already shown the same thing in another way: shard 0 gave 53,995,644 tokens on Modal and locally with the same settings.

**A correction.** I expected the real tokenizer, trained on 20 times more text, to pack noticeably more text into each token than the small local ones (4.70 bytes per token). It doesn't: 4.671 on the validation shard, and on 2,000 validation documents 4.713, against 4.705 for a tokenizer trained on 100M characters of one shard. The local 4.70 had been measured on the shard that tokenizer learned from, which flattered it. Measured on held-out text, a tokenizer trained on 100M characters already compresses almost as well.

**What we learned.** A number measured on the data a model was fitted to is an optimistic number, even for something as simple as a tokenizer. And a pipeline whose every output has a checksum is cheap to trust: one re-tokenized shard here confirmed the run there.

**Next.** Phase 2: the model, Muon and AdamW, the data loader, DDP, checkpoints and evaluation, with notebook sections 2–6.

## December 19, 2026 · Phase 2, part 1: the model

**Goal.** Write the model ([`track3/model.py`](../track3/model.py), [`track3/attention.py`](../track3/attention.py)) in nanochat's current recipe, and prove it is the same model nanochat trains, since nanochat's numbers are what the budget rests on. Phase 2 comes in parts, each with its notebook section: the model; Muon and AdamW; the data loader, DDP and checkpoints; the training loop and its Modal job; evaluation; SFT and DPO.

**What the model is.** nanochat (commit `92d63d4`) has moved past the plan's list of block parts. Besides RoPE, QK-norm, ReLU², untied embeddings and soft-capped logits, it has sliding-window attention (three layers in four see 512 of 2,048 tokens), value embeddings on alternate layers, learned per-layer residual scalars, a "smear" of the previous token's embedding and a "backout" that subtracts the middle layer's output. We include all of it: the plan is to reach GPT-2's score with nanochat's recipe, not with a subset. The only addition is the optional per-head output gate for the Phase 4 test, which starts as exactly 1 so a gated model starts out identical to an ungated one.

**Observed.**

| Check | Result |
| --- | --- |
| Parameters, depth 12 and 24 | 286,261,730 and 1,384,122,122: the same as nanochat's model |
| FLOPs per token, depth 24 | 4,775,225,616, the same as nanochat's estimate |
| Same weights loaded into both models | Identical logits (largest difference 0.0), with grouped-query attention and sliding windows on |
| Causality | Changing tokens from position t on leaves every earlier prediction bit-identical, for every variant |
| Attention | Matches a longhand implementation for windows 0–100 and 1, 2 and 4 KV heads |
| Loss at initialisation | 10.397 on real tokens; ln(32,768) = 10.397 |

The 58 tests run in about 7 seconds on a CPU. The nanochat comparison runs only when `TRACK3_NANOCHAT` points to a nanochat clone, since nanochat isn't a dependency. The FlashAttention-3 backend needs a Hopper GPU, so the pilot checks it against PyTorch's attention before any long run.

**What we learned.** Depth 24 has 1.38B parameters, but 604M of them (44%) are value-embedding tables, which are lookups and cost no FLOPs. So nanochat sizes its runs by the 730M "scaling" parameters: at its 9.5 tokens per scaling parameter, depth 24 wants 6.9B tokens, and Phase 1 prepared 10.24B. Also, a reference's comments can be stale: nanochat's code says the short window is "2048 -> 768", but its arithmetic gives 512, and 512 is what its model uses; ours matches the arithmetic, which is what the test checks.

**Next.** Part 2: Muon and AdamW, with notebook section 3.

## December 19, 2026 · Phase 2, part 2: Muon and AdamW

**Goal.** Write the optimizer ([`track3/optim.py`](../track3/optim.py)) and its schedules ([`track3/schedule.py`](../track3/schedule.py)) as nanochat has them, and prove they are the same.

**What the optimizer is.** AdamW for the embeddings, output head and scalars; Muon for every matrix in the blocks. nanochat's Muon (commit `92d63d4`) is not the original: it orthogonalises with Polar Express instead of Newton-Schulz, and adds MuonEq, Muon+, NorMuon and cautious weight decay. We keep all of it, as the research notes decided after ApexLM: "keep nanochat's". nanochat also syncs gradients inside the optimizer, sharding its state across GPUs (ZeRO-2 style), instead of using PyTorch's DDP. This part is the single-process maths; part 3 adds the multi-GPU communication.

**The schedules and the depth rules.** For depth 24 they give 2^20 tokens per step (the 1M nanochat uses at depth 24), 6,612 steps, 6.93B tokens, learning rates scaled by √2 and Muon weight decay 0.060.

**Observed.**

| Check | Result |
| --- | --- |
| Against nanochat's optimizer | From the same weights, batches and schedule, every parameter identical after each of 6 steps |
| AdamW | Matches `torch.optim.AdamW` |
| Orthogonalising | A 100x spread of singular values comes out between 0.3 and 1.2 |
| First Muon step | Norm exactly lr x sqrt(min(m, n)) |
| Cautious weight decay | Applied only where the update and the weight have the same sign |
| Resume | Saving model and optimizer mid-run and restoring them gives bit-identical later steps |

71 CPU tests in about 9 seconds (the nanochat comparisons opt-in, as before).

**A small-scale illustration (notebook section 3).** On the depth-4 model with the same batches and schedule, Muon and AdamW ended 100 CPU steps at a loss of 7.28–7.37, against 7.93–7.97 for AdamW alone, in two runs. Looking for why, the dead MLP neurons turned up: AdamW alone at 3e-3 left 5–43% of some layers' neurons never firing, depending on the batches, and Muon none in any run. An illustration, not a benchmark: the batch is tiny and AdamW was tried at only two learning rates.

**What we learned.** "Muon" now names a family: the nanochat version has five refinements on top of the original, so "we use Muon" says little without the code. Also, a surprising number in a demo (202 of 256 gradient directions exactly zero) was worth chasing before writing around it: it was real (neurons that never fire), not a bug, and it became part of the lesson. And numbers from one small run vary: the notebook text now quotes ranges across runs.

**Next.** Part 3: the data loader over the token files, multi-GPU training with the sharded optimizer, and checkpoints, tested with two CPU processes against one.

## December 19, 2026 · Phase 2, part 3: the data loader, several processes, checkpoints

**Goal.** The pieces that let the model and optimizer run for hours across 8 GPUs and survive being stopped: a loader that packs Phase 1's token files into rows ([`track3/data.py`](../track3/data.py)), the optimizer's multi-process mode ([`track3/distributed.py`](../track3/distributed.py), `MuonAdamW.step`), checkpoints ([`track3/checkpoint.py`](../track3/checkpoint.py)) and the core training step ([`track3/train.py`](../track3/train.py)).

**What they are.** The loader is nanochat's: every row starts at a document, documents are packed best-fit from a buffer of about 1,000, and when none fits the shortest is cropped. Unlike nanochat's, ours resumes exactly: its state, buffer included, goes into every checkpoint. The multi-process optimizer is also nanochat's: no DDP, gradients averaged inside the optimizer, and each process holding state only for its share of the weights (ZeRO-2). Checkpoints are written into a temporary directory and renamed into place only when every process has finished.

**Observed.**

| Check | Result |
| --- | --- |
| Packing | Identical rows to a line-by-line transcription of nanochat's loop |
| Resume (loader) | Identical batches after restoring its state from JSON |
| Processes | Disjoint documents per process |
| 2 processes against 1 (CPU, gloo) | Same weights after 3 steps, up to about 1e-5 (the order of floating-point additions) |
| Stop, checkpoint, resume in fresh processes | Bit-identical weights to a run that never stopped |
| A save that crashes midway | The previous checkpoint stays the latest, and nothing half-written appears |

84 tests (80 run by default) in about 30 seconds.

**Two things found.**

1. *A PyTorch trap.* On the CPU backend (gloo, PyTorch 2.8), `reduce_scatter_tensor` with `ReduceOp.AVG` silently returns the sum. nanochat runs only on GPUs (NCCL), where AVG works, so a faithful copy would have applied gradients twice too large in our CPU tests. Our helpers ask for a sum and divide; a test checks it. Breaking that on purpose, both that test and the 2-against-1 test failed, so the comparison is sensitive enough to catch it.
2. *How much packing throws away, and a correction.* A quick simulation said 22.6% of tokens discarded once the buffer filled with long documents, which would have left about 7.9B trainable tokens of Phase 1's 10.24B. On that, 30 more shards were tokenized, giving 11,851,623,260 training tokens in 220 files. The real loader then measured **11.4%**: nanochat refills its buffer 128 documents at a time, so even with nearly all 1,000 long, each refill brings fresh short documents, and my simulation, refilling one at a time, didn't. So the extra shards were cheap margin rather than a need: about 10.5B trainable tokens now, against 6.93B for depth 24 and about 9.1B without them. Measuring with the real code, not a sketch of it, is the lesson.

**Next.** Part 4: the training loop around `train_step` (logging, evaluation, checkpoints on a timer, the spike and stall guards) and its Modal job, with notebook section 5.

## December 19, 2026 · Section 4 on Colab: one bug, and a trap that depends on the version

**Observed.** On Colab with a T4, section 4 matched the local run (6.7% discarded on one shard, exact loader resume, 2 processes against 1 within 6.0e-06) until 4.5, which crashed: its data loader made batches on the CPU while the model was on the GPU. Local runs were CPU-only, so they never saw it. Fixed by passing `device=DEVICE`.

**And the gloo trap didn't happen on Colab.** Colab's PyTorch returned the correct average for `reduce_scatter_tensor` with `ReduceOp.AVG`; the pinned PyTorch 2.8 returns the sum. So the trap belongs to particular versions. The helpers' sum-then-divide is right on both, so nothing in the training code changes; the notebook's probe now prints the PyTorch version and says which behaviour it found.

**What we learned.** A notebook that is only ever run on one kind of machine has only been tested on that kind of machine: CPU locally, a T4 on Colab and H100s on Modal will each find different things. And a finding about a library is a finding about one version of it, so it should say which.

## December 19, 2026 · Phase 2, part 4: the trainer and the Modal launcher

**Goal.** Turn the parts into runs the 8×H100 node can do unattended: the training loop ([`track3/trainer.py`](../track3/trainer.py)), validation bits per byte ([`track3/evaluate.py`](../track3/evaluate.py)) and the launcher for Phases 3–5 ([`track3/modal_train.py`](../track3/modal_train.py)). Written and tested on CPUs; nothing has run on a GPU yet.

**What the trainer does.** Logs loss, tokens per second, MFU, memory and a running cost to `metrics.jsonl`; measures validation bits per byte every 250 steps; checkpoints every 30 minutes, at milestones and on every stop; stops cleanly at a step, a cost cap (turned into a time limit) or a `STOP` file; and guards the run three ways: rollback to the last checkpoint on a NaN or a loss that stays above 3 times its running average, a watchdog that ends a hung process, and a flag on steps much slower than usual (a silent recompile, as ApexLM had). The launcher has one preset per GPU phase (smoke, pilot, rehearsal, full), checks every setting on the laptop before anything is billed, and lets a run be stopped from the terminal with a checkpoint.

**Observed (CPU).**

| Check | Result |
| --- | --- |
| Tiny run (2 layers, patterned data) | Loss from 10.4 (chance) to under half that in 40 steps; validation falls |
| Stop at step 15, resume, finish | Identical losses and bit-identical weights to an unstopped run |
| The same with 2 processes (torchrun, gloo), stop at 7 | Identical too |
| NaN forced at step 12 | Rolled back to the step-10 checkpoint, finished with finite loss |
| NaN with no rollbacks allowed | Stopped, reason recorded, no checkpoint overwritten |
| Bits per byte | Matches a hand count; token byte lengths add up to the text's UTF-8 size, emoji and accents included |
| Launcher | Imports without PyTorch (as `uv run modal` has none); every preset is a valid config; a typo'd setting fails before launch |

Notebook section 5, run locally on the CPU (depth 4, real ClimbMix tokens, 20 steps): loss 10.4 to 7.9, exact resume, the spike guard rolled back once and finished. 102 tests, 98 run by default.

**Decisions.**

- *A checkpoint at step 0.* So the spike guard always has somewhere to go back to. At depth 24 it is about 17 GB to write; the pilot measures how long that takes.
- *The cap is per call.* Each preset converts its USD cap to a time limit, keeping 10% for start-up, the final checkpoint and evaluation. A resumed run gets a new cap, so the workspace spending limit stays the hard stop.
- *No automatic retries.* A retry after a real bug would bill again for the same failure. Relaunching resumes anyway.
- *The pilot's throughput gate:* at least 480,000 tokens/s at depth 24. That puts the full run's 6.93B tokens at no more than 4.0 hours of steps (USD 153), inside the plan's USD 170 maximum with room for overheads. nanochat's runs work out to 0.95–1.17M tokens/s.
- *FlashAttention-3 is checked before use.* The trainer compares it with PyTorch's attention for each window size and won't start if they disagree. The kernel is pinned to a revision with a build for our PyTorch 2.8 and CUDA 12.8.

**What we learned.** Most of a trainer is not the training step: it is deciding when to stop, what to save, and what to do when something goes wrong, and each of those can be tested on a laptop with a two-layer model. The one thing that can't be is speed, which is why the pilot exists.

**Next.** Part 5, CORE evaluation; then part 6, the SFT and DPO code. The pilot waits for both, as the plan requires all Phase 2 code before the first GPU run.

## December 19, 2026 · Part 4 on Codespaces and Colab: GPU rounding, not a resume bug

**Observed.** Codespaces: 98 passed, 4 skipped (4 min 54 s, against 1 min 44 s on a faster machine). Colab with a T4: all 33 code cells ran; sections 1–4 repeated earlier numbers. Section 5: bits per byte counted 21 bytes for a 21-byte text; the depth-4 run went from 10.40 to about 6.5 in 200 steps (validation 2.168 → 1.997 bits per byte, about 0.16 s a step); the spike guard rolled back once and finished. Stopped at 100 and resumed, the run's losses differed from an unstopped one by up to 3.8e-3.

**Diagnosis.** Two possible causes: GPU rounding, or a checkpoint that restores something only approximately. They give different patterns, so the logs were split at the stop: the two runs already differed at step 11, long before either stopped (largest difference 1.1e-3 over steps 0–99), and the gap grew afterwards (3.8e-3 over steps 100–199). Both runs did identical work before step 100, so only the order of floating-point additions in some GPU kernels can explain it. The resume is exact: on a CPU, where that order is fixed, the tests find no difference at all. The notebook now prints this split and a verdict (PR #34).

**What we learned.** Bit-identical runs are a CPU property. On GPUs, compare curves, and when two runs differ, find the first step where they do: it says which part of the run to suspect.

## December 19, 2026 · Phase 2, part 5: CORE

**Goal.** The score Track 3 is judged by, computed exactly as nanochat computes it ([`track3/core_eval.py`](../track3/core_eval.py)), with its tasks downloaded and checked ([`track3/core_bundle.py`](../track3/core_bundle.py)), and run by the trainer at the end of the rehearsal and the full run.

**What CORE is.** 22 tasks from the DCLM paper, scored from the model's next-token losses with nothing sampled: multiple choice (lowest mean loss over each answer's tokens), schema (which context makes the shared ending likeliest) and exact-match language modelling (every answer token must be the top prediction). Each accuracy is centered so chance scores 0, and CORE is their mean. 91,037 examples in all.

**Observed.**

| Check | Result |
| --- | --- |
| Against nanochat's code, on its bundle | Identical prompts, token positions, losses and answers on all 22 tasks (5 examples each, a depth-2 model) |
| Known answers | A model that always predicts the next token gets every exact-match answer; one that always expects " cat" picks " cat" exactly when it is right |
| Centering and the mean | Match the formula |
| 1 process against 2 (torchrun, from a checkpoint) | Identical results |
| A changed task file | Training refuses to start, before step 0 |
| Notebook section 6 (CPU, section 5's depth-4 model, 8 tasks × 100 examples) | CORE −0.05, at chance as expected; OpenBookQA 0.11 against a 0.25 chance shows a small model's word preferences can work against the right answers |

**Decisions.**

- *nanochat's code, kept line for line where it decides a score,* rather than rewritten: any difference would make our CORE incomparable with the 0.256525 target.
- *The bundle is downloaded, never committed* (its datasets have their own licences), but every file CORE reads is checked against a recorded SHA-256. The record was taken from a copy of the bundle on Hugging Face, because Claude's session can't reach nanochat's download address, then confirmed in Codespaces against nanochat's own download: all 23 files match (zip: 26,060,410 bytes, SHA-256 `90a7c19e…`).
- *Full CORE at the end, not along the way.* With 500 examples per task, sampling alone moves an accuracy by about ±2 points; nanochat's leaderboard scores every example once, at the end. The presets keep minutes back from the cost cap for it.
- *pyyaml and jinja2* are now declared dependencies (they were already installed, through other packages).

**Next.** Part 6, the SFT and DPO code.

## December 19, 2026 · Part 5 on Colab, and Phase 2 part 6a: the chat model's engine and ChatCORE

**Part 5 on Colab (T4, commit `fd2a1c5`).** All 37 code cells ran. Section 6 downloaded the recorded bundle (26,060,410 bytes, `90a7c19e…`), all files checked; the tiny model scored CORE 0.011 on 8 tasks × 100 examples in 12 s, at chance. Section 5's resume check again found GPU rounding, not the resume (first difference at step 11).

**Part 6a goal.** Everything SFT, DPO and chatting need apart from the training itself, as nanochat does it: conversations as tokens with the SFT mask ([`track3/conversation.py`](../track3/conversation.py)), the chat datasets ([`track3/chat_tasks.py`](../track3/chat_tasks.py)), a KV cache and nanochat's engine with the calculator ([`track3/engine.py`](../track3/engine.py)), the HumanEval sandbox ([`track3/execution.py`](../track3/execution.py)) and ChatCORE ([`track3/chat_eval.py`](../track3/chat_eval.py)). Choices made today: SFT and DPO (DPO is ours; nanochat has RL instead), nanochat's SFT mix, the calculator tool, ChatCORE with all five tasks.

**Observed (CPU).**

| Check | Result |
| --- | --- |
| Datasets, against nanochat's task classes | Identical conversations from SmolTalk (test), MMLU (auxiliary_train and test), GSM8K, ARC-Easy and HumanEval |
| Rendering, against nanochat's methods | Identical token IDs and masks, and identical completion prompts |
| KV cache | Logits equal to the full forward pass (within 1e-6), with short windows, the head gate, and a prompt in two chunks |
| Engine, against nanochat's engine driving our model | Identical tokens, greedy and sampled, 3 samples per GSM8K prompt |
| Engine against the cache-free `generate` | Identical greedy tokens |
| Calculator | Runs and masks its output; refuses powers and anything but arithmetic or `.count` |
| Categorical eval, against nanochat's | Identical accuracy on 48 ARC-Easy questions |
| ChatCORE from a checkpoint, 1 process against 2 | Identical results |
| Downloads | Pinned files checked by SHA-256; a changed file is refused and nothing half-written stays |

**One difference from nanochat, on purpose.** When a prompt reaches the cache in more than one chunk, nanochat's smear (which mixes the previous token's embedding into the next one) skips the first token of each later chunk, so its logits drift from the full forward pass (3.7e-3 in our test). nanochat's engine never feeds a prompt in chunks, so it never shows; ours carries the previous token over, and the test above checks it. For the engine's one-chunk prefill the two agree exactly.

**What we learned.** A KV cache has to reproduce every part of the forward pass that looks backwards: attention, the sliding windows, and the smear. And less work isn't always less time: generating 200 tokens with a 37M model, the cache computed about 100 times fewer token positions, which was 7 times faster on a CPU (2.9 s against 0.4 s) and no faster on Colab's T4 (1.2 s both). At that size a GPU's step time is spent launching kernels, not computing; the saving shows when the model or the sequence is large.

**Next.** Part 6b: the SFT trainer, DPO, the FP16 export, and the Modal presets for Phase 6.

## December 19, 2026 · Phase 2, part 6b: SFT, DPO, the export, and Phase 2 complete

**Part 6a on Colab (T4, commit `9f2f9a6`).** All 42 code cells ran; sections 1–6 repeated earlier numbers (section 5 ended at 1.9975 bits per byte, against 1.9972, with GPU rounding from step 11 as before). The KV cache gave the same tokens, at 1.2 s against 1.2 s (see part 6a's entry).

**Goal.** The last of the code before any GPU run: SFT ([`track3/sft.py`](../track3/sft.py), nanochat's `chat_sft.py` ported), DPO ([`track3/dpo.py`](../track3/dpo.py), ours), the float16 export ([`track3/export.py`](../track3/export.py)), a chat helper ([`track3/chat.py`](../track3/chat.py)), and Phase 6's presets (`sft-d12`, `sft`, `dpo`, `--action chatcore`, `--action export`).

**Decisions.**

- *SFT is nanochat's,* down to the loader (a test compares it with a transcription of nanochat's), the schedule (flat, then linear to 0 over the second half), the warm-started optimizer (momentum kept, learning rates reset to 0.8× the base run's) and one pass over the mix.
- *DPO data: UltraFeedback binarized* (MIT, the set Zephyr used), ties dropped, conversations over 1,024 tokens skipped rather than cut. β = 0.1; the learning rate is 2% of SFT's on the node, a starting point to check: nanochat has no DPO to copy.
- *A batch with no assistant token* (possible when a long user turn fills a row) gave a NaN loss, which stopped a tiny run. The loss is now written as the sum over assistant tokens divided by their count, which is nanochat's mean whenever there is at least one, and 0 otherwise.
- *Conversations are cut to the row length* when rendered, as nanochat's are (2,048 tokens for 2,048-token rows); without that, a conversation longer than a row could never be placed, and the tiny runs filled whole batches with padding.
- *Each split is read once per process,* shared by the tasks that use it: SmolTalk's training split takes 1.8 GB in memory, and the mix uses MMLU's and GSM8K's several times. Loading them separately ran out of memory in a 7 GB sandbox.

**Observed (CPU).**

| Check | Result |
| --- | --- |
| SFT loader against nanochat's, transcribed | Identical rows and targets, 1 process and rank 1 of 2 |
| SFT rows | Whole conversations only; targets only on the assistant's tokens |
| SFT stopped at step 5 and resumed | Identical losses to an unstopped run |
| SFT warm start | The base run's momentum loaded; learning rates 0.8× the fresh ones |
| DPO loss | Matches the formula; log 2 when the policy is the reference; a few steps raise the margin |
| DPO's log-probabilities | Sum exactly over the answer's tokens |
| SFT then DPO, 2 processes | Both finish |
| Export | float16, logits within 0.05 of float32, a damaged file refused |
| Notebook 7.6–7.8 on the CPU | SFT 30 steps (validation 2.11 bits per byte, ChatCORE 0.016 on a subset, at chance); DPO from log 2; export and a two-turn chat |

**What we learned.** Most of what can go wrong in fine-tuning shows up only at small scale or at the edges: a row with no trainable token, a conversation longer than a row, a dataset read five times. A tiny run on real data found all three before any GPU was rented.

**On Codespaces and Colab (December 20).** Codespaces: 141 passed, 8 skipped. Colab T4 (commit `b8332d4`): all 46 code cells ran. SFT of section 5's model, 300 steps: validation 2.038 → 1.755 → 1.565 bits per byte, and its chat replies took the shape of SmolTalk's ("I'm glad to help…") while saying nothing; ChatCORE −0.045 on the subset, at chance. DPO, 512 pairs with `lr_frac` 0.1: validation loss rose from 0.693 to 0.72–0.78, "chosen preferred" 48–55%. The model fitted the pairs it saw, nothing that carried over. The notebook now uses the node's 0.02, and the Phase 6 check stands: keep DPO only if its validation loss ends below log 2.

**What we learned, again.** A loss that starts exactly where theory says (log 2) shows the code is right; it says nothing about whether the method helps. Those are two separate checks, and the second can only be judged on held-out data.

**Next.** Phase 2 is complete. Then Phase 3, the pilot: the first paid GPU run, following the Runbook.

## December 20, 2026 · Phase 3, smoke runs and pilot

**Observed.** App `ap-9owwyE7jOblYmW2bS8EBVT`, commit `369c021`. The image built in about 80 s and 8 × H100 80GB came up; then every process stopped at the FlashAttention-3 check, before the model was built: `kernels` 0.19.3 refuses kernels from publishers the Hugging Face Hub hasn't marked trusted (`varunneal/flash-attention-3`, nanochat's kernel), unless told otherwise. About a minute of GPU time.

**Fix.** Trust exactly that repository, at the pinned commit (`trust_remote_code=[FA3_REPO]`), nothing else; a test checks the call. Also bound each process's GPU when joining the NCCL group, which silences NCCL's "device unknown" warning and the hang it warns about.

**Smoke run 2** (`ap-9Skw5JrI9tZVRtzaesCcbE`): past the trust check, `kernels` 0.19.3 then asked the Hub for `api/kernels/varunneal/flash-attention-3/...` and got 401 "Repository Not Found". Since 0.19 it looks kernels up as a new *kernel* repository type; nanochat's FA3 kernel is an ordinary model repository (last changed March 20, 2026). **Fix:** pin `kernels==0.12.3` (released the same day as the kernel's revision, and within nanochat's `>=0.11.7`), which downloads `build/torch28-cxx11-cu128-x86_64-linux` from the model repository; the trust argument, which 0.12.3 doesn't have, is gone again.

**Smoke run 3:** FlashAttention-3 downloaded and loaded, and the run got as far as the first compiled training step, which failed: `torch.compile` traced *into* the kernel loader (a `functools.cache` doesn't stop it), down to the kernel hub's version parsing, and crashed. **Fix:** load FA3 once, eagerly, when the model is built (`load_fa3`), so compiled code reads a global, as nanochat does by loading its kernel at import. A test compiles a model with a stand-in kernel (`fullgraph=True`) and checks the loader is never reached.

**Smoke run 4** passed: FA3 within bf16 rounding of PyTorch attention, 129 ms a step at depth 12, CORE 0.063 after 300 steps. **Pilot** (depth 24, 200 steps in two calls) passed its gates: about 805,000 tokens/s against 480,000, a median step of 1.30 s against 2.18, peak memory 54 GB against 75, and the second call resumed at step 100 with the same validation (1.2680). Modal preempted the CPU *driver* during the second call and restarted it on the same input; the new driver started the calls again while the training call still ran. Here the repeats only reached step 200 after it was saved and did nothing, but in the full run that would be two 8-GPU containers on one run. **Fix:** the driver is non-preemptible (CPU billed at 3x; GPU containers can't be).

**What we learned.** A library's behaviour changed under us twice between nanochat's version and ours; pinning the version that matches the pinned kernel would have avoided both. The trainer's check-first design made each a one-minute failure instead of a crash mid-run.

## December 20, 2026 · Phases 4 and 5: the rehearsal and the full run

**Goal and setup.** Phase 4: one rehearsal at depth 12, head gate off (the gate-on A/B was dropped). Phase 5, at commit `0bfef89` (the launch fix, PR #42): `--preset full --max-usd 150`, run `full-d24`, depth 24, 6,612 steps of 1,048,576 tokens. The question: does nanochat's recipe, written again in `track3/`, reach GPT-2 XL's CORE of 0.256525 on ClimbMix?

**Observed.** The rehearsal finished its schedule with CORE 0.137 and 0.845 validation bits per byte. The first full run was cancelled at step 342, about 8 minutes in, when the Codespace that launched it was stopped ([Modal journal](cloud-walker-Modal.md)). The second (`ap-dr2ZOF7LBvaqDhtuEhbgJe`) ran the whole schedule: 6,933,184,512 tokens, 8,844 s of training (9,829 s for the call, with compile, checkpoints and CORE), a median step of 1.28 s, about 818,000 tokens/s, 49% MFU, 54.1 GB peak per GPU, 14.4% of tokens discarded by the packing loader, no rollbacks. Validation bits per byte fell from 0.979 at step 250 to 0.7106 at step 5,750 and **0.6998** at the end. About one step in 40 took 1.6–2.3 s instead of 1.28; together they cost under 1% of the run.

| Result | Value |
| --- | --- |
| CORE, all 22 tasks, every example | **0.2584** (GPT-2 XL: 0.256525) |
| Strongest tasks (accuracy) | PIQA 0.744, ARC-Easy 0.685, Winograd 0.678, HellaSwag 0.566 |
| At or below their chance baseline | BoolQ 0.547 (centered −0.19), CommonsenseQA 0.206, `bigbench_repeat_copy_logic` 0 of 32 |
| Modal, December, all of Track 3 | USD 126.64 billed, USD 96.64 after the USD 30 credit |

**Diagnosis.** The target is met by 0.002. nanochat's seven runs of the same recipe on ClimbMix scored 0.251–0.268 (mean 0.257), so this run sits inside that spread, slightly above its mean: it reproduces the recipe's result, and the claim it supports is "GPT-2 XL's level", not "better than GPT-2 XL". Losing the cancelled run cost about USD 10 and led to the `spawn` launch, 15-minute checkpoints and a detach test that proved a run survives the Codespace stopping.

**What we learned.** The model has about 0.73B parameters that do the scaling work and 0.60B more in value embeddings, which are cheap lookups. Counting by scaling parameters, the run used 9.5 tokens each, the ratio nanochat's recipe is tuned for; counting every parameter it is 5.0, a quarter of the Chinchilla ratio. For scale, llm.c's GPT-2 XL reproduction trained on 32B tokens; this run reached the same CORE on about a fifth of that.

**Next.** Phase 6: lower Modal's spend limit (charges after credits) to this month's charges plus Phase 6's cap, download the chat data on CPUs, then SFT, DPO, ChatCORE and the float16 export for chatting on Colab.

## December 20, 2026 · Phase 6: SFT, DPO, ChatCORE and the release

**Goal and setup.** Turn `full-d24` (CORE 0.2584) into a chat model: SFT on nanochat's mix (smol-smoltalk, MMLU auxiliary train, GSM8K train; 789,759 conversations, one pass), then DPO on 20,000 UltraFeedback pairs, then ChatCORE on both and a float16 export for a T4. The optional `sft-d12` test was skipped: Phase 2 had run SFT end to end on a tiny model, and a problem on the node would show in the first minutes anyway.

**Observed.**

- **SFT** stopped at its time limit at step 277 of 466 (59%): the preset's USD 14 cap allowed 15 minutes, and the first step took 375 s (compiling, and loading the base model's optimizer state). It saved a checkpoint, and a second call with `--max-usd 18` resumed at step 277 with the schedule where it left off (the first step compiled again, 355 s) and finished one pass. 1,433 s of training in all, about 1.5 s a step, 700,000 tokens/s. Validation fell from 0.4334 bits per byte at step 0 to 0.2994, 0.2744 and **0.2693** at steps 200, 400 and 466, with no spike-guard stop. ChatCORE on its subset (every multiple-choice question, 24 GSM8K and HumanEval problems) rose from 0.208 to 0.213 and 0.231.
- **DPO** ran 312 steps of 64 pairs in 113 s of training (about 0.35 s a step, β 0.1). Validation on 500 held-out pairs: DPO loss 0.6931 at step 0, as it must be when the policy and the reference are the same model; 0.5964 at step 50; lowest 0.5446 at step 200; **0.5479** at the end, with the chosen answer preferred on **70.6%** of pairs. The gain came in the first 50 steps.
- **ChatCORE**, 500 problems per task (all 164 for HumanEval), both models in parallel, about 6 minutes each:

| Task | SFT | DPO |
| --- | --- | --- |
| ARC-Easy | 60.8% | 60.6% |
| ARC-Challenge | 47.2% | 45.8% |
| MMLU | 34.2% | 35.4% |
| GSM8K | 4.2% (21) | 1.4% (7) |
| HumanEval | 11.0% (18) | 11.0% (18) |
| **ChatCORE** | **0.2096** | 0.2029 |

- **Exports:** `model.pt` SHA-256 `d4de2f98…77f6` (SFT) and `7415d116…1ef7` (DPO), 1,384,122,122 parameters each, 2,768,299,869 bytes.
- **Chat on a T4** ([transcripts](../notebooks/Track3_Chat_Transcripts_2026-12-20.md)): fluent, well-organised answers; Rayleigh scattering and Paris right in outline; confident errors of fact (Rayleigh "German", Leonardo "buried in Paris", Shakespeare "born August 23, 1565"); 3 × 12 − 5 answered as 8 (SFT) and 3 (DPO); a "four-line poem" that runs on; and a typo, "califorinia", answered with an invented state, "Caledonia", capital "Tartarus". DPO answers in bold, numbered lists, and lost track of "he" in a follow-up question that SFT kept.

**Diagnosis and decision.** Both SFT checks pass (loss and validation fell; ChatCORE well above the base model's ≈0). Both DPO checks pass too (validation loss below 0.693, preference accuracy above 50%), but DPO did not improve ChatCORE: with 500 questions per task, gaps of about 3 points are noise, and GSM8K's fall from 21 to 7 correct (about 2.7 standard errors) is the one real difference. A plausible cause, not tested: UltraFeedback's preferred answers are long chat replies, which pull the model away from the short step-by-step style that SFT's GSM8K data taught. **The SFT model is the chat model of record;** DPO is released for comparison.

**The release.** Both models are on Hugging Face under CC BY-NC 4.0 as `xqzr200/Llama-CS336-Track3-1.4B-SFT` and `-DPO`. Their names start with "Llama" because smol-smoltalk includes data written by Llama 3.1 405B, whose licence asks for that ([data licence](Plan.md#data-licence)). Getting the files home took three tries: the Modal Volume's web page won't download files over 16 MiB, and a browser download through a Codespaces forwarded port broke every 5 minutes (`BrokenPipeError`, restarting from zero), so the exports went over in 700 MB pieces and were joined on the Mac, with every hash checked. They were uploaded through Hugging Face's web page. The [chat notebook](../notebooks/Track3_Chat.ipynb) downloads them, checks the hashes and reproduces the December 20 answers word for word.

**What we learned.** A preference score and a task score measure different things: DPO did exactly what its loss asked (prefer UltraFeedback's chosen answers on unseen pairs) and still made the model slightly worse at the tasks ChatCORE measures. Post-training is a choice of what to optimise, and the evaluation decides which model to keep. Also: a cost cap has to include the fixed costs of each call (here about 6 minutes of compiling), not just the steps.

**Cost.** Phase 6 billed USD 29.46 (estimate at the planning rate: about USD 32). All of Track 3 on Modal in December: **USD 156.10**, USD 126.10 after Modal's USD 30 credit, against the USD 300 limit.

**Next.** The old smoke, pilot and rehearsal runs were deleted from the Volume the same day, keeping `full-d24`, `sft-d24`, `dpo-d24` and the exports. Then SmolOCR.

## Entry template

Append a dated entry above this template.

- **Goal and setup** — Commit, dataset revision, checkpoint step, and the question for the session.
- **Observed** — Relevant commands or metrics, including units, checkpoint steps, sample prompts, or exact error text.
- **Diagnosis and fix** — What was tried, why it was chosen, and what verified the result. Mark an open hypothesis as such.
- **What we learned** — Explain one model or training concept in terms of the run.
- **Next** — The next concrete action and the evidence to collect.
