"""Run a chat command against the tests' small datasets.

    chat_worker.py RECORD HUB -- ARGS...                 track3.chat_eval with ARGS
    chat_worker.py RECORD HUB --module M --config FILE   M's main (track3.sft or track3.dpo)
"""

import importlib
import sys

from track3 import chat_tasks

if __name__ == "__main__":
    chat_tasks.RECORD = sys.argv[1]
    chat_tasks.HF = sys.argv[2]
    if sys.argv[3] == "--module":
        module = importlib.import_module(sys.argv[4])
        sys.argv = [sys.argv[0], *sys.argv[5:]]
    else:
        module = importlib.import_module("track3.chat_eval")
        sys.argv = [sys.argv[0], *sys.argv[4:]]
    module.main()
