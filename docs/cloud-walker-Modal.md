# Cloud walker — Modal

A chronological journal of running this project on Modal. Record what happened to the jobs, what they cost, and how we recovered when something went wrong. The [learning log](Learning-Progress.md) records the model and experiments. The [runbook](Runbook.md) holds the commands.

## November 13, 2026 · Set up the cloud workflow

Codespaces is the control computer. It runs the Modal CLI, starts jobs, and reads logs and artifacts. On Modal, CPU functions were to prepare FineWeb-Edu and generate samples, and one H100 was to run pretraining or SST-5 fine-tuning. (That plan changed on November 22; see below.) The named Volume `cs336-llama-adaptation-artifacts` stores the tokenizer, token streams, checkpoints, and results across invocations.

The repository's devcontainer, locked dependencies, and CPU CI are in place. Local verification covered preparation of the full dataset and checkpoint resume. First live preparation, CUDA image build, H100 timings, and actual Modal spend are pending.

## Lessons carried forward from CMU 11-768

| What happened during 11-768 | What we carry into this project |
| --- | --- |
| The workspace showed a $20 spend limit before a planned larger run. We caught it on the billing page and adjusted the schedule while the limit increase was being handled. | Check both limits before a long run. Modal's workspace usage limit applies before credits, and the spend limit applies to out-of-pocket charges. Our **US$200** is a project budget. Read current headroom in the workspace. |
| An app was stopped during the next experiment's cold start. The experiment failed, while the Volume still held the earlier checkpoints. | Check the app ID and wait for a committed checkpoint before assuming work can resume. Record the last committed step if an app stops unexpectedly. |
| The TextCraft trainer continued after the Codespace closed once it ran in Modal. The overnight run later hit stalled requests. | Submit jobs with `modal run --detach`, save each app ID, and use logs and checkpoint metrics to verify progress after reconnecting. An active app and an advancing training step are two different signals. |
| First-step timing was much slower on a cold trainer than on a warmed server. | Record image build, resource wait, initialization, and steady training separately where the logs allow. Forecast the next segment using steady throughput plus the observed overhead. |

[11-768 Modal journal](https://github.com/xqzr2000/cmu-11-768-assignment-3/blob/main/docs/cloud-walker-Modal.md) · [Modal budgets](https://modal.com/docs/guide/budgets) · [Detached runs](https://modal.com/docs/cli/latest/run) · [Volumes](https://modal.com/docs/guide/volumes)

## What to measure on the first 8×H100 pilot

- Record the launch time, app ID, image build time, time waiting for GPUs, start-up time and time to the first training step, each separately.
- Record sustained tokens/s, MFU and peak GPU memory per device once training is steady, and how long a checkpoint takes to save and commit.
- Stop the pilot, relaunch it, and record the step and loss on both sides of the resume.
- Record the pilot's billed cost and the running project total. Label estimates and billed figures separately.
- If the job fails, capture the first relevant error and the last successful checkpoint or log line. Note what changed before the retry and how the retry was verified.

## November 22, 2026 · New plan: Modal is for Track 3

The 124M model (Track 2) never ran on Modal. It trained on Colab instead, with hourly checkpoints on Drive and compute units that come with the subscription. Its Stage 1 finished on a Colab L4. The old 124M Modal code (`modal_app.py`, `llama_lab/`) is deleted.

Modal is now for **Track 3, a GPT-2 XL-class model trained with a modern recipe on one 8×H100 node** ([plan](Plan.md)). Each phase has its own spending cap: about USD 60 for data, the pilot and a small rehearsal, then a cap for the full run set from the pilot's measured cost (expected USD 100–200).

What's different from the single-H100 plan:

- An 8×H100 node costs about USD 35/h with CPU and memory, so a stuck job costs USD 35 an hour, not 4. The stall guard and a tight workspace budget limit matter more.
- A function call still runs at most 24 hours. The full run is expected to take 3–6 hours, but it's written to resume anyway.
- Checkpoints grow to roughly 11–17 GB, so saving and committing them takes real time, which the pilot measures.

## Journal entry template

Append a dated entry above this template.

- **Workload** — Date, app ID, run ID, stage, CPU/GPU, and intended runtime.
- **Timeline** — Launch, first progress, last checkpoint, and end state.
- **Measurements** — Throughput, peak memory, GPU time, estimated or billed cost, and running project total.
- **Issue and recovery** — Symptom, evidence, diagnosis, fix, and the result of the next attempt.
- **Decision** — What to change for the next session and why.

## December 6, 2026 · Track 3 paused

No Track 3 job ever ran on Modal. Track 3 is paused before Phase 0: its USD 180–290 would buy a ~1.4B model far weaker than open models of its size, and the budget goes to [SmolOCR](https://github.com/xqzr2000/Russells_SmolOCR), a document-OCR model on the pretrained SmolLM2-1.7B, which reuses the Modal habits recorded here. The [plan](Plan.md) and the [runbook](Runbook.md) are kept for when Track 3 resumes.

## December 19, 2026 · Track 3 restarted, prices re-checked

Still no Track 3 job on Modal. Track 3 restarted with **USD 300**, moved from SmolOCR, as a hard limit for all phases ([plan](Plan.md)). The reason is Anthropic's December 18 [announcement](https://www.anthropic.com/news/expanding-safeguards-ai-research) that its next Opus model will block help with LLM pretraining work, so the data is prepared first and the code for every later phase is written before the first GPU run.

Modal's [pricing page](https://modal.com/pricing), checked today:

| Item | November plan | December 19 |
| --- | --- | --- |
| H100 | USD 3.95/h | USD 0.001192/s, about USD 4.29/h |
| 8×H100 node, with CPU and memory | about USD 35/h | **about USD 38/h** |
| Starter plan credits | USD 30/month | USD 30/month |
| Volume storage | first 1 TiB included | first 1 TiB per month free, then USD 0.09 per GiB-month |

The full-run estimate becomes USD 85–170 (2.2–4.4 h on ClimbMix). The data (about 10B tokens, ≈20 GB) and a few 11–17 GB checkpoints fit well inside the free TiB, so keeping them on the Volume between phases costs nothing extra. Before Phase 1, set the workspace budget limit to the Phase 1 cap, not to the USD 300 total.

## December 19, 2026 · Phase 1 on Modal

**Workload.** `track3/modal_data.py`, CPUs only, Volume `cs336-track3` (Volumes v2). A new API token was made for this workspace first; the old token and its Codespaces secrets had expired and were deleted, and the new token went into the Codespaces secrets `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`.

**Timeline.**

| Run | App | What happened |
| --- | --- | --- |
| Small test | `ap-QGEVFuZKItoIGWMVy2XyUV` | 2 training shards and the validation shard, tokenizer on 200M characters. Image built in 9 s. Passed. Shard 0 gave 53,995,644 tokens, the same count as the local run with the same settings |
| Full run | `ap-zRtcmIOc0Rsj44VnDHKwCV`, `--detach` | Downloads (20 containers), tokenizer (one 16-core container, 86 s), tokenizing (up to 40 containers, 18–37 s per shard), manifest. About 8 minutes in all. Passed |

**Measurements.** 17.5 GB of raw shards and 20.47 GB of token files on the Volume, well inside the free 1 TiB. Billed: **USD 0.85** for both runs, against the Phase 1 cap of USD 10. Running project total: USD 0.85 of 300.

**Issue.** The workspace budget limit was USD 1,000, far above the Track 3 total. It is harmless on CPUs but not on an 8×H100 node at about USD 38 an hour, so it is to be set to this month's spend plus the next phase's cap before Phase 3.

**Decision.** Keep the raw shards on the Volume: re-tokenizing costs well under a dollar, downloading again costs time. Nothing in Phase 1 needs repeating.

## December 19, 2026 · 30 more shards

**Why.** A quick simulation suggested the data loader would discard about 23% of tokens when packing rows, leaving too little margin over depth 24's 6.93B. The real loader later measured 11.4% ([learning log](Learning-Progress.md)), so this was margin rather than need.

**What ran.** Three separate stages with `--train-shards 220`, not `--stage all`, which would have retrained the tokenizer and redone every token file. Download (`ap-ClaPgkUtZEVaRL3bCoFrBX`): shards 190–219, 30 × about 92 MB, 191 skipped. Tokenize (`ap-bwUrsql5H26TjgFjDjNxIB`): 30 shards at 16–28 s each, 191 skipped. Manifest (`ap-Zcy7743jODSS182a6bgC8e`): all 221 files re-checked, all checks passed.

**Measurements.** 220 training files, 11,851,623,260 tokens (23.70 GB); 20.3 GB of raw shards on the Volume. The billed cost of these three runs is to be read from the usage page; the estimate was under USD 0.30.

## December 20, 2026 · Full run cancelled at step 342

**Workload.** Phase 5, `--preset full`, run `full-d24`, app `ap-2nTYV9kyBYVkvAkCiu7sSD`, 8×H100, cap USD 150 per call; about 141 minutes of training planned.

**Timeline.** Launched with `--detach` from Codespaces shortly after midnight (Vancouver time). Step lines matched the pilot, so the Codespace was stopped. At 08:29:58 UTC the log shows `Received a cancellation signal while processing input … Successfully canceled input`; training went on for about 73 seconds, to step 342, and the container was then killed. No traceback. Only `step_000000` was on the Volume: the first 30-minute checkpoint never came.

**Measurements.** About 818,000 tok/s, 49.4% MFU, 54.1 GB per GPU, loss 3.07 at step 342, validation 0.979 bits per byte at step 250. The steps cost about USD 7.60 by the log's count, plus start-up and compile; the bill is to be read from the usage page.

**Issue and recovery.** The launcher's local entrypoint waited on the driver with `.remote()`. `--detach` keeps the app alive when the terminal goes away, but the call the terminal was waiting on was cancelled, and the driver's training call with it. Fix: the launchers start the driver (and the Phase 1 pipeline) with `spawn` and print its call ID, as Modal's long-training example does; the full run checkpoints every 15 minutes instead of 30; the training function commits the Volume as soon as a new checkpoint is complete; and `--action detach-test` checks the whole thing on a CPU for a few cents.

**Decision.** Run the detach test, stopping the Codespace, before relaunching. The relaunch uses the same command and run name: it resumes from `step_000000`, a fresh start, and drops the logged steps 1–342.

## December 20, 2026 · Full run finished

**Workload.** Phase 5, `--preset full --max-usd 150`, run `full-d24`, app `ap-dr2ZOF7LBvaqDhtuEhbgJe`, 8×H100, launched with `spawn` after the detach test passed with the Codespace stopped. The Codespace was kept on for the run anyway.

**Timeline.** It restarted from `step_000000`, trained all 6,612 steps (`stop_reason: done`), then ran CORE on every example: 9,829 s for the call, 8,844 s of it training.

**Measurements.** Median 1.28 s a step, about 818,000 tokens/s, 49% MFU, 54.1 GB per GPU; the log's estimate for the training steps was USD 93.35. CORE **0.2584**, validation 0.6998 bits per byte. Modal's usage page for December: **USD 126.64** used, USD 96.64 after USD 30 of credits, for all of Track 3 so far. Running project total: USD 126.64 of 300 (USD 96.64 paid).

**Limits.** The billing page has two: a *usage limit* of USD 1,000, set by Modal (credits included), and a *spend limit* that I set, on charges after credits; when charges pass it, every workload in the workspace stops. The spend limit was USD 300, the whole Track 3 budget.

**Decision.** Before Phase 6, lower the spend limit to December's charges so far plus Phase 6's cap: USD 96.64 + about 25, so about USD 125 (SFT 14, DPO 4, plus ChatCORE). It counts charges, not the USD 126.64 total, because the USD 30 credit is already used up. **Set to USD 150** in the end, a looser ceiling chosen on the billing page.

## December 20, 2026 · Phase 6 on the node

**Workload.** All on 8×H100 unless noted.

| Step | App | What happened |
| --- | --- | --- |
| Chat data | `ap-l1ojSVKKmOR4dI4uziEOD9`, CPU | 14 files, 1,258,213,812 bytes, all checked against `track3/assets/chat_data.json` |
| SFT, call 1 | `ap-uNwNuzlTF9YCAlwBmiR163` | 19:14–19:32 UTC. Stopped at its time limit (USD 14 cap, 15 minutes) at step 277 of 466: the first step took 375 s to compile and load |
| SFT, call 2 | `ap-SJuC77FRbDqO5uHSACKknp` | `--max-usd 18`; resumed at step 277, compiled again (355 s), finished at step 466, about 14 minutes |
| DPO | `ap-PlMrwMqbRlbsHi6FSUnNIk` | `--max-usd 12`; 312 steps in 113 s of training, about 5 minutes for the call |
| ChatCORE | `ap-chxtNE07vnt28o76OKeDyk` (SFT), `ap-ogQyv5AqplHxHEm7PeW0F3` (DPO) | In parallel, about 6 minutes each, mostly GSM8K's 500 generated answers (about 210 s) and HumanEval (about 105 s) |
| Exports | `ap-OUfFU9Tghgvy8qGvoAv1rW`, `ap-NjBglda3uQ4qHQrNWmYGaa`, CPU | float16, 2,768,299,869 bytes each, in `/vol/exports/` |

**Measurements.** About USD 32 at the planning rate of USD 38 an hour: SFT about 21 (33 minutes over two calls), DPO about 3, ChatCORE about 8; the CPU steps cost cents. **Billed: USD 29.46**, read from the usage page (December total USD 126.64 → 156.10, all of it charges since the USD 30 credit was already spent). Running project total: **USD 156.10 of 300** (USD 126.10 paid after the credit). The Volume held 228.3 GiB after the exports, mostly checkpoints.

**Issues and recovery.**
- **Caps too tight.** SFT's USD 14 and DPO's USD 4 were sized from step times and left out each call's fixed start-up, about 6 minutes of compiling for SFT. Raised to USD 25 and 6 in `track3/modal_train.py`.
- **Getting the files out.** The Volume's web page won't download files over 16 MiB. A browser download through a Codespaces forwarded port broke after about 5 minutes every time (`BrokenPipeError`), restarting from zero. Splitting each tar into 700 MB pieces worked; `modal volume get` on your own machine is the direct route.

**Decision.** Keep `full-d24`, `sft-d24`, `dpo-d24` and `exports/`; delete the smoke, pilot and rehearsal runs and `_detach_test` once the release is checked.
