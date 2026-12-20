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
