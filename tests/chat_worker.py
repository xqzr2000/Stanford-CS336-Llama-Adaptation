"""Run track3.chat_eval's CLI against the tests' small datasets: chat_worker.py RECORD HUB -- ARGS..."""

import sys

from track3 import chat_eval, chat_tasks

if __name__ == "__main__":
    chat_tasks.RECORD = sys.argv[1]
    chat_tasks.HF = sys.argv[2]
    sys.argv = [sys.argv[0], *sys.argv[4:]]
    chat_eval.main()
