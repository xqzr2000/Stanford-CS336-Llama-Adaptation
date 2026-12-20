# Track 3 assets

The small files from the Phase 1 run on Modal (December 19, 2026, app `ap-zRtcmIOc0Rsj44VnDHKwCV`), copied from the Volume `cs336-track3`. The token files themselves (20.47 GB) stay on the Volume.

| File | What it is |
| --- | --- |
| `tokenizer/tokenizer.json` | The trained 32,768-entry tokenizer (the BPE part; special tokens are added by `track3.tokenizer`) |
| `tokenizer/tokenizer_meta.json` | Vocabulary size, special-token IDs and the SHA-256 of `tokenizer.json` (`1b835ca8…`) |
| `tokenizer/training.json` | What the tokenizer learned from (2B characters of shards 0–11) and its check results |
| `climbmix_manifest.json` | Every token file on the Volume (220 training shards, 11,851,623,260 tokens, and the validation shard), with its SHA-256, token and document counts, and its source shard's SHA-256. Updated after 30 shards were added (app `ap-Zcy7743jODSS182a6bgC8e`) |

Also here, for Phase 2's CORE evaluation:

| File | What it is |
| --- | --- |
| `core_bundle.json` | The size and SHA-256 of each of the 23 files CORE reads from nanochat's eval bundle (the task list, the chance baselines and 21 task files). The bundle itself is downloaded at run time, not committed; `track3.core_bundle.check_bundle` compares it with this record |

For Phase 2's chat code:

| File | What it is |
| --- | --- |
| `chat_data.json` | The eleven dataset splits SFT, DPO and ChatCORE read (SmolTalk, MMLU, GSM8K, ARC, HumanEval, UltraFeedback): Hugging Face's parquet export at a fixed revision, each file's size and SHA-256, and the dataset's licence. The files are downloaded at run time, not committed |

Load the tokenizer with:

```python
from track3.tokenizer import Track3Tokenizer
tok = Track3Tokenizer.load("track3/assets/tokenizer")   # checks the SHA-256 on load
```

**Check it yourself.** Tokenizing the validation shard (`shard_06542.parquet`) with this tokenizer reproduces the manifest's token file exactly: 54,051,546 tokens, SHA-256 `08b8ad83…`. Run `TRACK3_NETWORK=1 uv run --locked pytest -q -k reproduces` to download the shard and check it (about 1 minute).

**Licence.** The tokenizer was learned from NVIDIA's ClimbMix (CC BY-NC 4.0), so these files are shared under the same terms as Track 3's weights; see the [plan's data licence section](../../docs/Plan.md#data-licence).
