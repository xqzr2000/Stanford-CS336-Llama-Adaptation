# Runbook

> **Track 3 restarted on December 19, 2026**, before its first paid run; see the [plan](Plan.md). Each phase's pull request fills in its section below with the exact commands, the expected output and the numbers that mean pass or fail, so the run can be finished from this page alone ([why](Plan.md#working-without-claude)).

How to run Track 3 (the GPT-2 XL-class model on Modal) safely, phase by phase. The [plan](Plan.md) says what each phase does and what it may cost. This page says how to run it without surprises.

The training code doesn't exist yet. Each phase's pull request adds its exact commands, expected output and pass/fail numbers to the matching section below. Until then, this page holds the checks that apply to every paid run. A troubleshooting guide, with the place in the code for each fix, arrives with the trainer's pull request.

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

- **Always `--detach`.** The job keeps running after Codespaces closes. Save each app ID in the [Modal journal](cloud-walker-Modal.md).
- **Progress, not just "running".** An app can be running without training. Check that the logged step and the latest checkpoint advance.
- **Stop cleanly.** The trainer will save a checkpoint at a fixed interval and on a stop signal, so a stopped job resumes from its last checkpoint on the next launch. Phase 3 tests this.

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

## Phase 3 · Pilot

To be filled in with the trainer PR. What to record:

- Image build time, time waiting for GPUs, start-up time and time to the first step, each separately.
- Tokens/s and MFU once steady, peak GPU memory per device, and the time to save a checkpoint.
- A stop and resume across two function calls, with the step and loss on both sides.
- The billed cost of the pilot, from Modal's usage page.

## Phase 5 · Full run

To be filled in after the pilot: launch command, checkpoint interval, the cost-based stop rule, and the milestone checkpoints to keep.

## Recover from a failed or interrupted job

| Symptom | What to do |
| --- | --- |
| The job stopped or timed out | Check the last committed checkpoint and its step, then relaunch with the same run ID. It resumes there. |
| The app is running but the step doesn't advance | Stop it. Look for the first error in the log, record it in the journal, and fix it before relaunching. The stall guard should catch this on its own. |
| Loss spike or NaN | The spike guard (as in Track 2's notebook) rolls back automatically. If it keeps firing, stop and lower the learning rate or check the data at those steps. |
| Out of memory | Lower the per-GPU micro-batch. Gradient accumulation keeps the global batch, and the run's math, unchanged. |
| The budget limit stopped the job | Don't raise the limit mid-phase without updating the plan's cap and the reason in the journal. |
