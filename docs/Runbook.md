# Runbook

> **Track 3 restarted on December 19, 2026**, before its first paid run; see the [plan](Plan.md). Each phase's pull request fills in its section below with the exact commands, the expected output and the numbers that mean pass or fail, so the run can be finished from this page alone ([why](Plan.md#working-without-claude)).

How to run Track 3 (the GPT-2 XL-class model on Modal) safely, phase by phase. The [plan](Plan.md) says what each phase does and what it may cost. This page says how to run it without surprises.

Each phase's pull request adds its exact commands, expected output and pass/fail numbers to the matching section below. Phase 1's section is complete, and so is the pilot's (Phase 3); the rehearsal's and the full run's are filled in as their parts of the code arrive. Each section ends with what to do when a check fails, and where in the code the fix goes.

## Before every paid run

1. **Budget.** In the Modal workspace, check **Usage & Billing**: the remaining credits, the workspace budget limit and the spend limit. Set the limit just above the phase's cap in the [plan](Plan.md#phases-gates-and-spending-caps), and never so that Track 3's total could pass USD 300. A limit that stops a run is cheaper than an overrun.
2. **Gate.** Confirm the previous phase's gate was met and recorded in the [learning log](Learning-Progress.md).
3. **Code.** Run the CPU tests on the exact commit you'll launch, and note the commit hash.
4. **Estimate.** Write down the expected run time and cost: tokens ÷ measured tokens/s × USD 38 per node-hour for 8×H100. Before the pilot, use the plan's estimates.
5. **Stop condition.** Decide in advance when you'll stop the run by hand: a time, a step or a cost.

## Launch, watch, stop

Run these from Codespaces with the Modal CLI. They're standard Modal commands; only the app and function names will change per phase.

```bash
m() { uv run --locked modal "$@"; }   # define once per shell
m run --detach <app_file>.py::<function> [--options]   # starts the job; note the app ID it prints
m app list                                             # running apps
m app logs ap-APP_ID                                   # follow the log
m app stop ap-APP_ID                                   # stop a job (it should save a checkpoint first)
m volume ls <volume> <path>                            # check checkpoints and metrics
m volume get <volume> <path> -                         # read a small file, e.g. metrics
```

- **Always `--detach`, and wait for the call ID.** `--detach` keeps the app alive, but a call that your terminal is still waiting on is cancelled when the terminal goes away. The Track 3 launchers start their work with `spawn` and print `started function call fc-…`; only after that line is it safe to close the terminal or stop the Codespace. (On December 20 the launcher still waited with `.remote()`, and stopping the Codespace cancelled the full run at step 342.) Save each app ID in the [Modal journal](cloud-walker-Modal.md).
- **Progress, not just "running".** An app can be running without training. Check that the logged step and the latest checkpoint advance.
- **Stop cleanly.** The trainer saves a checkpoint at a fixed interval and on a stop signal, so a stopped job resumes from its last checkpoint on the next launch. Phase 3 tests this.

## Phase 1 · Data

Turns ClimbMix into token files on the Modal Volume `cs336-track3`, on CPUs only. Code: [`track3/modal_data.py`](../track3/modal_data.py), which wraps the four steps in [`track3/pipeline.py`](../track3/pipeline.py). To see each step at small scale first, run section 1 of the [walkthrough notebook](../notebooks/Track3_Walkthrough.ipynb).

**What it does.** Downloads training shards 0–219 (0–189 until December 19, 2026) and the validation shard 6542 from the pinned revision of `karpathy/climbmix-400b-shuffle`, checking each against Hugging Face's SHA-256. Trains the 32,768-entry tokenizer on the first 2B characters of shards 0–11, then tokenizes all 191 shards into `uint16` files, then writes `manifest.json` and verifies every file against it.

**Expected time and cost.** About 15–45 minutes, an estimate until it has run. About USD 1–3 of CPU time, inside the Starter plan's monthly credit. The cap is USD 10.

### Before you launch

1. Budget: set the workspace budget limit to **USD 10**, the Phase 1 cap (see [Before every paid run](#before-every-paid-run)).
2. Code: on the exact commit you'll launch, run the tests. Note the commit hash.

```bash
git log -1 --format=%h
uv run --locked --extra cpu pytest -q                              # expect: all pass; the skips are opt-in tests (network, nanochat)
TRACK3_NETWORK=1 uv run --locked pytest -q -k real_shard           # optional: downloads one real shard (92 MB) and checks its SHA-256
```

### Launch and watch

```bash
m run --detach -m track3.modal_data --stage all                    # note the app ID it prints
m app logs ap-APP_ID                                               # follow progress
```

The whole pipeline runs inside one small Modal function, so it keeps going after Codespaces closes. The log prints one line per stage:

```text
[download] 221 shards, 20.3 GB on the Volume
[tokenizer] trained on 12 shards in ... s; special IDs 32759..32767
[tokenize] 20/221 shards done (last: shard_00xxx.bin, 54,0xx,xxx tokens)
...
[manifest]
train: 220 files, ~11,850,000,000 tokens (~23.7 GB), ~18,600,000 documents, ~4.7 bytes per token
val: 1 files, ~54,000,000 tokens (0.11 GB), 84,992 documents, ~4.7 bytes per token
[manifest] all checks passed; tokens/manifest.json written
```

Each stage skips work that is already done. To repeat one stage, add `--stage download`, `tokenizer`, `tokenize` or `manifest`.

### Pass or fail

| Check | Pass | Where to look |
| --- | --- | --- |
| Downloads | 221 shards, each 91–93 MB, about 20.3 GB in all | `[download]` line; `m volume ls cs336-track3 climbmix/raw` |
| Tokenizer | 32,768 entries; special IDs 32,759–32,767; `check_problems` empty | `m volume get cs336-track3 climbmix/tokenizer/training.json -` |
| Training tokens | 11.6–12.1B in 220 files (about 54M per shard) | `[manifest]` lines |
| Validation tokens | 53–55M from `shard_06542.parquet`, 84,992 documents | `[manifest]` lines |
| Bytes per token | 4.6–5.0 for both splits. Local runs with tokenizers trained on 100–200M characters gave 4.66–4.70 | `[manifest]` lines |
| Manifest | `all checks passed`; `climbmix/tokens/manifest.json` exists and `manifest.failed.json` doesn't | `m volume ls cs336-track3 climbmix/tokens` |
| Cost | under USD 5 billed; stop and investigate above USD 10 | Modal's usage page |

The token counts come from two local runs on shards 0 and 6542 (December 19, 2026): 53,995,644 and 54,049,298 tokens for shard 0, and 54,108,192 and 54,171,602 for shard 6542, with tokenizers trained on 200M and 100M characters. The real tokenizer learns from 2B characters, so its numbers will differ slightly.

### If something fails

| Symptom | What to do |
| --- | --- |
| `SHA-256 ... != expected` in a download | It retries five times. If it still fails, the download is being cut off: re-run `--stage download`; finished shards are skipped |
| `training text only supported N BPE entries` | The tokenizer saw too little text: check that shards 0–11 are on the Volume, or raise `--max-chars` |
| The tokenizer container runs out of memory | Raise `memory=` in `train_tokenizer` (now 32 GiB) and re-run `--stage tokenizer` |
| `[manifest] FAILED` | Read the problems in the log, or `m volume get cs336-track3 climbmix/tokens/manifest.failed.json -`. For a damaged shard, delete its two files (`m volume rm cs336-track3 climbmix/tokens/shard_00042.bin`, then the `.json`), then re-run `--stage tokenize` and `--stage manifest` |
| A shard was tokenized with a different tokenizer | Happens if the tokenizer was retrained. `--stage tokenize` redoes every shard whose recorded tokenizer checksum differs |

### First run, December 19, 2026

Passed every check. App `ap-zRtcmIOc0Rsj44VnDHKwCV`, about 8 minutes from launch to manifest, after a small test run (`--train-shards 2 --tokenizer-shards 1 --max-chars 200000000`, app `ap-QGEVFuZKItoIGWMVy2XyUV`). Both cost USD 0.85 together.

| Check | Result |
| --- | --- |
| Downloads | 191 shards, 17.5 GB |
| Tokenizer | 32,768 entries, IDs 32,759–32,767, checks passed, trained in 86 s on 16 cores |
| Training tokens | 10,236,009,374 in 190 files, 16,076,800 documents |
| Validation tokens | 54,051,546, 84,992 documents |
| Bytes per token | 4.6859 train, 4.6711 validation |
| Tokenizing | 18–37 s per shard on 4 cores |

### Extension, December 19, 2026: 30 more shards

To leave margin over the tokens the loader discards when packing rows, shards 190–219 were added with three stages, so the tokenizer and the existing token files stayed as they were:

```bash
m run -m track3.modal_data --stage download --train-shards 220   # ap-ClaPgkUtZEVaRL3bCoFrBX: 30 downloaded, 191 skipped
m run -m track3.modal_data --stage tokenize --train-shards 220   # ap-bwUrsql5H26TjgFjDjNxIB: 30 tokenized, 191 skipped
m run -m track3.modal_data --stage manifest --train-shards 220   # ap-Zcy7743jODSS182a6bgC8e: all checks passed
```

Result: **11,851,623,260 training tokens** in 220 files (23.70 GB), 18,613,248 documents, 4.6861 bytes per token. The first 190 files' entries are identical to the first run's manifest, and the validation file is unchanged.

### Record

- In the [Modal journal](cloud-walker-Modal.md): the app ID, each stage's time, and the billed cost.
- In the [learning log](Learning-Progress.md): the token totals, bytes per token, and the tokenizer's SHA-256.
- Copy the small files into the repository, so readers can check the data without Modal: `tokenizer.json`, `tokenizer_meta.json`, `training.json` and `manifest.json` (about 3 MB together).

## Phases 3–5 · Training on the node

All three GPU phases use one launcher, [`track3/modal_train.py`](../track3/modal_train.py), with a preset per phase. It starts one function call on 8 H100s (pinned with `H100!`, so Modal doesn't swap in H200s and change the measurements), which runs [`track3/trainer.py`](../track3/trainer.py) with `torchrun`, 8 processes. Each run lives in `/vol/runs/<run>` on the `cs336-track3` Volume: `checkpoints/`, `metrics.jsonl` (one line per step, plus validation and events), `summary.json`, and `launch.json`, the exact settings it ran with.

**Starting a run whose directory has a checkpoint resumes it.** After any stop, failure or cap, the same command carries on from the last checkpoint.

```bash
m() { uv run --locked modal "$@"; }
m run --detach -m track3.modal_train --preset smoke                 # starts it; note the app ID
m app logs ap-APP_ID                                                # follow it
m run -m track3.modal_train --action status --run smoke-d12         # last steps, validation, checkpoints, summary
m run -m track3.modal_train --action stop --run smoke-d12           # stop cleanly: checkpoint, validation, exit
m run -m track3.modal_train --action core --run smoke-d12           # CORE on the run's latest checkpoint, 8 GPUs
m volume get cs336-track3 runs/smoke-d12/metrics.jsonl metrics.jsonl  # the whole log, for plotting
```

**Closing Codespaces.** Wait for the launcher's `started function call fc-…` line; after it, closing the terminal or stopping the Codespace doesn't touch the run. To check this on your account without a GPU (a few cents): `m run --detach -m track3.modal_train --action detach-test`, stop the Codespace as soon as the call ID prints, come back after 6 minutes or more, and run `m run -m track3.modal_train --action status --run _detach_test`. `summary.finished: true` with 12 beats means a run survives the terminal.

`--action stop` asks the run to stop through a small Modal Dict (`cs336-track3-control`); the function checks it every 20 seconds and the trainer before every step, so it stops within about half a minute, after saving. Prefer it to `m app stop`, which kills the run without a checkpoint (it still resumes from the last periodic one).

| Preset | Run name | What | Cap per call (USD) |
| --- | --- | --- | ---: |
| `smoke` | `smoke-d12` | Depth 12: 300 of its 1,995 steps, then CORE on 50 examples per task | 8 |
| `pilot` | `pilot-d24` | Depth 24: two calls, stopping at step 100 and resuming to 200; no CORE | 10 each |
| `rehearsal` | `rehearsal-d12-gate-off` | Depth 12, the whole schedule (1.05B tokens), then the full CORE | 17 |
| `full` | `full-d24` | Depth 24, the whole schedule (6,612 steps, 6.93B tokens), then the full CORE | 170 |

Options: `--run NAME` (another directory), `--max-usd N` (another cap), `--overrides '{"key": value}'` (any [`TrainConfig`](../track3/config.py) field, such as `{"device_batch_size": 8}`). The launcher checks the settings on your machine before anything is billed.

**What the cap means.** It is converted into a time limit for one call, 90% of `cap ÷ USD 38 × 60` minutes, minus a reserve for the final CORE (1 minute for the smoke run, 8 for the rehearsal, 10 for the full run), counted from when training code starts. At the limit, the trainer saves, evaluates and exits. Container start-up and image pulls come before that clock, so the bill can run a little over; the 10% margin is for that, the final checkpoint and evaluation. **The cap is per call:** a resumed run gets a fresh one. The workspace spending limit is the hard stop.

**Costs in the log.** Each step line shows `~USD`, the cost of the training steps so far at USD 38 an hour. It leaves out start-up, compiling, checkpoints and evaluation; the bill is in Modal's *Usage* page.

### Phase 3 · Pilot

#### Before you launch

1. The checks in [Before every paid run](#before-every-paid-run). Set the workspace spending limit to this month's spend so far + USD 30 (Phase 3's cap).
2. The CPU tests pass on the commit you launch: `uv run --locked --extra cpu pytest -q` (0 failed).
3. The CORE tasks are on the Volume. Once, on CPUs (a few cents): `m run -m track3.modal_data --stage eval-bundle`. It prints the zip's SHA-256 (recorded: `90a7c19e…`) and the bundle's file names; it fails if any file CORE reads differs from [`track3/assets/core_bundle.json`](../track3/assets/core_bundle.json).
4. The Volume holds Phase 1's data: `m volume ls cs336-track3 climbmix/tokens | grep -c '\.bin'` prints 221 (220 training files and the validation file), the same listing includes `manifest.json`, and `m volume ls cs336-track3 climbmix/tokenizer` shows `tokenizer.json` and `tokenizer_meta.json`.

#### 3a. Smoke run (depth 12, 300 steps, about 10 minutes, at most USD 8)

```bash
m run --detach -m track3.modal_train --preset smoke
```

What you should see in the log, in order: the image build (first time only, a few minutes, not on the GPUs); `nvidia-smi` listing 8 × `NVIDIA H100 80GB HBM3`; `FlashAttention-3 against PyTorch attention, largest difference by window: {...}`; the model line (`depth 12: 286M parameters`, `1995 steps of 524,288 tokens`, `8 processes x 1 passes x 32 x 2048`); a slow step 0 (compiling, a minute or two); then steady steps. At step 300: a checkpoint, validation bits per byte, then 22 CORE lines (50 examples per task) and `CORE 0.0…`: near zero after 300 steps, which is expected; this only tests that CORE runs on the node. Note how long the 22 lines take.

#### 3b. Pilot (depth 24, 200 steps over two calls, at most USD 20)

```bash
m run --detach -m track3.modal_train --preset pilot
```

The first call trains steps 0–99 and stops with `max_steps`; the second starts in a new container, resumes from `step_000100` and trains to 200. Both summaries are printed at the end, and `--action status --run pilot-d24` shows them any time.

#### Pass or fail

| Check | Pass | Where to look |
| --- | --- | --- |
| FlashAttention-3 agrees with PyTorch's attention | Largest difference below 0.05 for every window (the trainer refuses to start otherwise) | The log's first lines |
| It learns | Smoke: loss falls from about 10.4 to below 6 by step 300. Pilot: below 7 by step 200 | `metrics.jsonl`, or the log |
| No spikes, no stalls | 0 rollbacks; no `STALL`, no `SPIKE GUARD` lines | Log, `summary.json` |
| No recompiles | After the first 20 steps, no step marked `SLOW STEP` except right after an evaluation or checkpoint | Log (`slow_step` in `metrics.jsonl`) |
| **Throughput (the gate)** | Pilot, median step time ≤ 2.18 s, i.e. ≥ 480,000 tokens/s: the full run's 6.93B tokens then take ≤ 4.0 h of steps, USD 153 at USD 38/h, leaving room for start-up, compiling, checkpoints and evaluation inside the USD 170 expected maximum | `median_step_seconds` in the pilot's summaries |
| Memory | Pilot `peak_memory_gb` below 75 (of 80) | `summary.json` |
| CORE runs on the node | The smoke run ends with 22 task lines and a CORE line, and `summary.json` has `core` | Log, `summary.json` |
| Resume across calls | The second pilot call starts at step 100 (`starting at step 100`), and its first losses continue the first call's curve | Log |
| Cost | Smoke + pilot billed ≤ USD 30 | Modal's *Usage* page |

For reference: nanochat's depth-24 ClimbMix runs take 1.65–2.02 h on 8×H100, about 0.95–1.17M tokens/s. MFU, from the same numbers: 480,000 tokens/s at depth 24 (4.78 GFLOP per token) is 29% of 8 H100s' bfloat16 peak; nanochat's speed would be 57–71%.

**Projected full-run cost** = 6,933,184,512 ÷ (tokens/s) ÷ 3,600 × 38, plus about 15 minutes of overhead (compiling, checkpoints every 30 minutes, evaluation every 250 steps). Write it in the learning log; it sets `--max-usd` for Phase 5.

#### If something fails

| Symptom | Likely cause | What to do |
| --- | --- | --- |
| `fa3 and sdpa disagree`, or an error loading the kernel | Kernel build or window convention | Read the differences per window. If only one window differs, the window convention is wrong (`track3/attention.py`, `causal_attention`). To go on without it: `--overrides '{"attention_backend": "sdpa"}'` (slower; measure it). |
| `CUDA out of memory` | Micro-batch too big | `--overrides '{"device_batch_size": 8}'`. The step's batch stays the same (more accumulation passes), so the run's math doesn't change. |
| Many `SLOW STEP` lines, falling tokens/s | Recompiles, or a slow data read | Look for `torch._dynamo` recompile warnings in the log. If none, the loader is waiting on the Volume: note it; copying the token files to local disk first is the fix (`track3/modal_train.py`, `train`). |
| `STALL` and exit code 3 | A process hung, often a collective | Relaunch the same command; it resumes. If it happens again at the same step, stop and look at the log before relaunching. |
| `SPIKE GUARD` | NaN or a jump in the loss | It rolls back on its own. After 3 rollbacks the run stops: check the learning rates in `launch.json` against the plan before relaunching. |
| Throughput below the gate | | Don't start Phase 5. Options from the plan: a smaller depth, fewer tokens, or fp8. |
| `eval bundle differs from the recorded one` (at start-up) | The bundle on the Volume changed or was damaged | Run `--stage eval-bundle` again; if it still differs, compare the printed SHA-256 values with `track3/assets/core_bundle.json` and record what changed before touching the record. |
| `sequence of N tokens exceeds the RoPE table` during CORE | A prompt longer than 10 × the training sequence length | Not expected at sequence length 2,048 (the longest CORE prompt is about 3,600 tokens). If it happens, note the task; `track3/model.py` sets the table's length. |

#### Record

- In the [Modal journal](cloud-walker-Modal.md): the app IDs, image build time, time to the first step, each call's billed cost.
- In the [learning log](Learning-Progress.md): median step time and tokens/s, MFU, peak memory, checkpoint save time (the gap in the log around a checkpoint), the resume, and the projected full-run cost.

### Phase 4 · Rehearsal

```bash
m run --detach -m track3.modal_train --preset rehearsal
m run --detach -m track3.modal_train --preset rehearsal --run rehearsal-d12-gate-on --overrides '{"head_gate": true}'
```

Run the second only if the first cost at most half of Phase 4's USD 35 cap ([plan](Plan.md#phases-gates-and-spending-caps)). On December 20 only the first was run (CORE 0.137, 0.845 bits per byte); the gate-on run was dropped and the head gate stayed off. Each ends with CORE on all 91,037 examples; the time it takes is the number to carry into Phase 5's budget.

| Check | Pass |
| --- | --- |
| The schedule behaves | `lrm` 1.0 after step 40, falling over the last 65% of steps to 0.05; no rollbacks |
| It learns | Validation bits per byte falls at every evaluation, and fastest during the decay |
| CORE | Clearly above zero (at least 0.05, several times the noise from sampling) and recorded with its 22 task scores. There is no published depth-12 ClimbMix figure to match; for scale, nanochat's log reports about 0.155 at depth 16 (an older version of its code) and 0.199 at depth 18, both trained on FineWeb-EDU, so expect less than those |
| Gate on or off | Keep the head gate only if the gate-on run beats gate-off on final validation bits per byte at equal cost. CORE differences smaller than about 0.01 are within the run-to-run spread and don't count |

If a rehearsal run stops at its cap before finishing, score it with `--action core --run NAME` and record that the schedule didn't complete.

### Phase 5 · Full run

```bash
m run --detach -m track3.modal_train --preset full --max-usd <the pilot's projection, at most 170>
```

Before launching, if the Codespace will be stopped while the run trains, run the detach test above once.

Checkpoints every 15 minutes (one rolling copy, plus the final one; each is committed to the Volume as soon as it is complete, so an interruption loses at most about USD 10 of steps), validation every 250 steps, and CORE on every example at the end, as nanochat's leaderboard does it. The stop rule is the cost cap. If the cap stops the run before the schedule ends, the final checkpoint is still scored: `m run -m track3.modal_train --action core --run full-d24`. The target is CORE above 0.256525 (GPT-2 XL); one run, one score ([plan](Plan.md#cost-model)).

## Phase 6 · Chat

Three steps on the node, each a preset of the same launcher ([`track3/modal_train.py`](../track3/modal_train.py)), then an export for chatting on Colab. The code is [`track3/sft.py`](../track3/sft.py), [`track3/dpo.py`](../track3/dpo.py), [`track3/chat_eval.py`](../track3/chat_eval.py) and [`track3/export.py`](../track3/export.py); notebook section 7 runs every step on a tiny model.

#### Before you launch

1. Phase 5 is finished: `--action status --run full-d24` shows a final checkpoint.
2. The chat datasets are on the Volume, once, on CPUs: `m run -m track3.modal_data --stage chat-data` (about 1.3 GB into `/vol/chat_data`; every file checked against [`track3/assets/chat_data.json`](../track3/assets/chat_data.json)).
3. Spending limit: this month's spend so far + about USD 35 (December 20 billed USD 29.46; the plan's Phase 6 cap of USD 20 was too low because each SFT call compiles for about 6 minutes). Modal's *spend limit* counts charges after credits. The caps below add up to more than that: they are ceilings, and the pilot's throughput says how close to them the runs will come. If the projection is over, skip `sft-d12` and score ChatCORE on a subset (below).

#### The steps

```bash
m run --detach -m track3.modal_train --preset sft-d12        # optional: SFT of the depth-12 rehearsal model, cap USD 5
m run --detach -m track3.modal_train --preset sft            # SFT of full-d24 -> sft-d24, cap USD 25 (was 14: too short)
m run --detach -m track3.modal_train --preset dpo            # DPO of sft-d24 -> dpo-d24, cap USD 6
m run -m track3.modal_train --action chatcore --run sft-d24 --max-per-task 500   # ChatCORE, 500 problems per task
m run -m track3.modal_train --action chatcore --run dpo-d24 --max-per-task 500   # the same for DPO, in a second terminal
m run -m track3.modal_train --action export --run sft-d24    # float16, to /vol/exports/sft-d24 (CPU, cents)
m run -m track3.modal_train --action export --run dpo-d24
```

SFT warm-starts the optimizer from the base run, which needs the same 8 processes; it does one pass over nanochat's mix (about 790,000 conversations), with validation every 200 steps and ChatCORE on a subset (every multiple-choice question, 24 GSM8K and HumanEval problems) every 200 steps and at the end. DPO trains on 20,000 UltraFeedback pairs, 64 per step, with validation on 500 held-out pairs every 50 steps. `--max-per-task` caps **every** task, the multiple-choice ones included: 500 means 500 ARC, MMLU and GSM8K questions each and all 164 HumanEval problems, about 6 minutes per model. Use `-1` for every problem: GSM8K's 1,319 answers are generated, so it takes longest. The `chatcore` and `export` actions wait for their result with `.remote()`, so keep the terminal open until they print it. HumanEval runs code the model wrote; [`track3/execution.py`](../track3/execution.py) guards against accidents, not hostile code, so run ChatCORE only in Modal containers and Colab runtimes, never on your own machine.

#### Pass or fail

| Check | Pass | Where |
| --- | --- | --- |
| SFT learns | Training loss and validation bits per byte fall; no `spike guard` stop | Log, `metrics.jsonl` |
| SFT's ChatCORE | Above 0 at the end, and above the base model's (which is at chance: it has never seen a conversation) | `summary.json` |
| DPO starts right | Validation loss at step 0 is 0.693 (log 2): policy and reference are the same model | Log |
| DPO helps | Validation loss below 0.693 and "chosen preferred" above 50% at the end. If not, keep `sft-d24` as the chat model: DPO is optional in the plan | `summary.json` |
| The chat model | ChatCORE of the model kept, recorded with its five task scores | `chatcore_step_*.json` |
| Export | `export.json` lists the source checkpoint and the SHA-256 of `model.pt` (about 2.8 GB) | `--action export` output |

There are no published ChatCORE figures for a ClimbMix-trained depth-24 model to compare with; the checks are relative (above chance, above the base model, DPO against SFT). nanochat describes its GPT-2-grade chat model as a bit like talking to a kindergartener; expect that.

#### Download, release and chat

**Download** each export (about 2.8 GB) to your machine. The Volume's web page can't download files over 16 MiB, so use the Modal CLI: `modal volume get cs336-track3 exports/sft-d24 ./sft-d24` on your own machine is the most direct. Through Codespaces, a browser download over a forwarded port breaks after about 5 minutes (December 20: every attempt ended in `BrokenPipeError` and restarted from zero), so split the file first and join it at home:

```bash
m volume get cs336-track3 exports/sft-d24 /workspaces/exports/          # in the Codespace
cd /workspaces/exports && tar -cf sft-d24.tar sft-d24 && split -b 700m -d sft-d24.tar sft-d24.tar.part && rm -r sft-d24 sft-d24.tar
python3 -m http.server 8000                                             # Ports tab: keep 8000 Private; download each part
```

On the Mac, `cat sft-d24.tar.part* > sft-d24.tar && tar -xf sft-d24.tar`, then compare `shasum -a 256 sft-d24/model.pt` with `export.json`'s `model_sha256`.

**Release** on Hugging Face (account `xqzr200`), from the folders on your machine: [`scripts/hf_upload_track3.py`](../scripts/hf_upload_track3.py) checks each folder's hashes, creates the repository, uploads it and adds the model card from [`docs/huggingface/`](huggingface).

**Chat** with [`notebooks/Track3_Chat.ipynb`](../notebooks/Track3_Chat.ipynb) on a Colab T4: it downloads the released models, checks their SHA-256 and runs the same prompts through both.

#### If something fails

| Symptom | What to do |
| --- | --- |
| `checkpoint was written by N processes` at SFT start | The base run used another number of processes: add `--overrides '{"load_optimizer": false}'` (fresh optimizer state; nanochat notes that is slightly worse) |
| SFT out of memory | `--overrides '{"device_batch_size": 8}'`; the batch per step stays the same |
| DPO out of memory | `--overrides '{"pairs_per_device": 2}'` (it holds two copies of the model) |
| DPO's validation loss rises from 0.693 | The learning rate is too high for this model: `--overrides '{"lr_frac": 0.005}'` and a new `--run` name |
| `chat data differs from the record` | Run `--stage chat-data` again; if it still differs, compare the printed paths with `track3/assets/chat_data.json` before changing anything |

#### Record

- In the [Modal journal](cloud-walker-Modal.md): app IDs and billed cost of each step.
- In the [learning log](Learning-Progress.md): SFT's and DPO's curves, ChatCORE of the base, SFT and DPO models with their task scores, and a few chat transcripts (good and bad).

## Recover from a failed or interrupted job

| Symptom | What to do |
| --- | --- |
| The job stopped or timed out | Check the last committed checkpoint and its step, then relaunch with the same run ID. It resumes there. |
| The log shows `Received a cancellation signal while processing input`, then the steps end | Something cancelled the call: `m app stop`, or (before December 20) the terminal that launched it going away. Relaunch with the same command; it resumes from the last checkpoint and drops the metrics lines after it. |
| The app is running but the step doesn't advance | Stop it. Look for the first error in the log, record it in the journal, and fix it before relaunching. The stall guard should catch this on its own. |
| Loss spike or NaN | The spike guard rolls back to the last checkpoint on its own and continues with new batches (`rollback` events in `metrics.jsonl`). After 3 rollbacks the run stops: lower the learning rate or check the data at those steps. |
| Out of memory | Lower the per-GPU micro-batch. Gradient accumulation keeps the global batch, and the run's math, unchanged. |
| The budget limit stopped the job | Don't raise the limit mid-phase without updating the plan's cap and the reason in the journal. |
