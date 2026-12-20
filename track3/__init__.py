"""Track 3: a GPT-2 XL-class model trained on one Modal 8xH100 node.

All Track 3 code lives in this package, once. The Modal jobs and the walkthrough
notebook (notebooks/Track3_Walkthrough.ipynb) both import it, so the notebook
runs exactly the code that Modal runs. See docs/Plan.md for the plan.

Phase 1 (data) modules:
    atomic     write files so readers never see half-written ones
    climbmix   where the pretraining data comes from, and its download
    tokenizer  the 32,768-entry byte-level BPE with nanochat's special tokens
    shards     turn one parquet shard of text into a uint16 token file
    manifest   record every token file with its checksum, and verify them
"""
