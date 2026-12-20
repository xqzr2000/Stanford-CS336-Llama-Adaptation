"""The chat datasets: SFT's training mix and ChatCORE's tests, as conversations.

nanochat's ``tasks/`` package (MIT, commit 92d63d4), ported with two changes: the
data directory is an argument (nanochat uses its own base directory), and the
files are pinned. Each split is Hugging Face's parquet export of the dataset,
the same files nanochat downloads, at a fixed revision of the export, with every
file's size and SHA-256 recorded in ``track3/assets/chat_data.json`` and checked
on download.

| Task | Hugging Face dataset | Licence | Used for |
| --- | --- | --- | --- |
| ``SmolTalk`` | HuggingFaceTB/smol-smoltalk | Apache 2.0 | SFT (460K conversations) |
| ``MMLU`` | cais/mmlu | MIT | SFT (auxiliary_train, teaches multiple choice) and ChatCORE (test) |
| ``GSM8K`` | openai/gsm8k | MIT | SFT (teaches arithmetic with the calculator) and ChatCORE (test) |
| ``ARC`` | allenai/ai2_arc | CC BY-SA 4.0 | ChatCORE (ARC-Easy and ARC-Challenge test) |
| ``HumanEval`` | openai/openai_humaneval | MIT | ChatCORE (runs the model's code, track3/execution.py) |
| ``UltraFeedback`` | HuggingFaceH4/ultrafeedback_binarized | MIT | DPO (chosen and rejected answers) |

No PyTorch import: the Modal data app downloads these on CPUs.
"""

from __future__ import annotations

import random
import re
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from track3.atomic import atomic_path, read_json, sha256_file

RECORD = Path(__file__).parent / "assets" / "chat_data.json"
HF = "https://huggingface.co/datasets"


# --- files ------------------------------------------------------------------------------------

def split_key(repo: str, subset: str, split: str) -> str:
    return f"{repo}|{subset}|{split}"


def split_files(data_dir: str | Path, repo: str, subset: str, split: str, download: bool = True) -> list[Path]:
    """The split's parquet files under ``data_dir``, downloaded and checked if missing.

    A file already present is checked by size (fast); ``check_chat_data`` checks SHA-256.
    """
    rec = read_json(RECORD)["splits"][split_key(repo, subset, split)]
    paths = []
    for f in rec["files"]:
        path = Path(data_dir) / repo.replace("/", "--") / f["path"]
        if not path.exists():
            if not download:
                raise FileNotFoundError(f"{path} (download it first: track3.chat_tasks.download_all)")
            path.parent.mkdir(parents=True, exist_ok=True)
            url = f"{HF}/{repo}/resolve/{rec['parquet_revision']}/{f['path']}"
            with atomic_path(path) as tmp, urllib.request.urlopen(url, timeout=600) as r, open(tmp, "wb") as out:
                while chunk := r.read(1 << 20):
                    out.write(chunk)
                out.flush()
                if sha256_file(tmp) != f["sha256"]:
                    raise RuntimeError(f"{url}: SHA-256 differs from track3/assets/chat_data.json")
        if path.stat().st_size != f["bytes"]:
            raise RuntimeError(f"{path}: {path.stat().st_size} bytes, recorded {f['bytes']}")
        paths.append(path)
    return paths


def download_all(data_dir: str | Path) -> list[Path]:
    """Every split SFT, DPO and ChatCORE read (about 1.3 GB, most of it SmolTalk's training split)."""
    out = []
    for key in read_json(RECORD)["splits"]:
        out += split_files(data_dir, *key.split("|"))
    return out


def check_chat_data(data_dir: str | Path) -> list[str]:
    """Problems with the downloaded files (an empty list means all match their SHA-256)."""
    problems = []
    for key, rec in read_json(RECORD)["splits"].items():
        repo = key.split("|")[0]
        for f in rec["files"]:
            path = Path(data_dir) / repo.replace("/", "--") / f["path"]
            if not path.exists():
                problems.append(f"{path}: missing")
            elif sha256_file(path) != f["sha256"]:
                problems.append(f"{path}: SHA-256 differs")
    return problems


class HubDataset:
    """A parquet table with lazy row access and a seeded shuffle (nanochat's stand-in for ``datasets``)."""

    def __init__(self, table, permutation=None):
        self.table = table
        self.permutation = permutation

    def __len__(self):
        return self.table.num_rows

    def shuffle(self, seed):
        return HubDataset(self.table, np.random.default_rng(seed).permutation(len(self)))

    def __getitem__(self, index):
        physical = index if self.permutation is None else int(self.permutation[index])
        return {column: self.table[column][physical].as_py() for column in self.table.column_names}


_TABLES: dict[tuple, pa.Table] = {}


def load_hub_dataset(data_dir, repo_id, subset="default", split="train", download=True) -> HubDataset:
    """A split as a table, read once per process and shared: the SFT mix uses MMLU's and GSM8K's
    training splits several times, and SmolTalk's is about 2 GB in memory."""
    key = (str(Path(data_dir).resolve()), repo_id, subset, split)
    if key not in _TABLES:
        paths = split_files(data_dir, repo_id, subset, split, download=download)
        _TABLES[key] = pa.concat_tables([pq.read_table(p) for p in paths])
    return HubDataset(_TABLES[key])


# --- tasks ------------------------------------------------------------------------------------

class Task:
    """A dataset of conversations, sliceable with start/stop/step, with its evaluation rule."""

    def __init__(self, start=0, stop=None, step=1):
        assert start >= 0, f"Start must be non-negative, got {start}"
        assert stop is None or stop >= start, f"Stop should be greater than or equal to start, got {stop} and {start}"
        assert step >= 1, f"Step must be strictly positive, got {step}"
        self.start, self.stop, self.step = start, stop, step

    @property
    def eval_type(self):  # 'generative' | 'categorical'
        raise NotImplementedError

    def num_examples(self):
        raise NotImplementedError

    def get_example(self, index):
        raise NotImplementedError

    def __len__(self):
        stop = self.num_examples() if self.stop is None else min(self.stop, self.num_examples())  # nanochat: no min
        num = (stop - self.start + self.step - 1) // self.step
        assert num >= 0, f"Negative number of examples???: {num}"
        return num

    def __getitem__(self, index: int):
        assert isinstance(index, int), f"Index must be an integer, got {type(index)}"
        return self.get_example(self.start + index * self.step)

    def evaluate(self, problem, completion):
        raise NotImplementedError


class TaskMixture(Task):
    """Several tasks, shuffled together with a fixed seed. Pass a task twice to see it twice."""

    def __init__(self, tasks, **kwargs):
        super().__init__(**kwargs)
        self.tasks = tasks
        self.lengths = [len(task) for task in self.tasks]
        self.num_conversations = sum(self.lengths)
        self.index_map = [(t, i) for t, n in enumerate(self.lengths) for i in range(n)]
        random.Random(42).shuffle(self.index_map)

    def num_examples(self):
        return self.num_conversations

    def get_example(self, index):
        assert 0 <= index < self.num_conversations, f"Index {index} out of range for mixture with {self.num_conversations} conversations"
        task_idx, local_idx = self.index_map[index]
        return self.tasks[task_idx][local_idx]


def render_mc(question, letters, choices):
    """A multiple-choice question as the user's message.

    Two details matter for small models (nanochat's notes): the letter goes after
    its choice, and there is no space before it, so "A" in the prompt is the same
    token as the answer "A".
    """
    query = f"Multiple Choice question: {question}\n"
    query += "".join([f"- {choice}={letter}\n" for letter, choice in zip(letters, choices)])
    query += "\nRespond only with the letter of the correct answer."
    return query


class SmolTalk(Task):
    """smol-smoltalk: general conversations. train is 460K rows, test 24K."""

    def __init__(self, data_dir, split, **kwargs):
        super().__init__(**kwargs)
        assert split in ["train", "test"], "SmolTalk split must be train|test"
        self.ds = load_hub_dataset(data_dir, "HuggingFaceTB/smol-smoltalk", split=split).shuffle(seed=42)
        self.length = len(self.ds)

    def num_examples(self):
        return self.length

    def get_example(self, index):
        messages = self.ds[index]["messages"]
        assert len(messages) >= 1
        rest = messages[1:] if messages[0]["role"] == "system" else messages
        assert len(rest) >= 2, "SmolTalk messages must have at least 2 messages"
        for i, message in enumerate(rest):
            expected = "user" if i % 2 == 0 else "assistant"
            assert message["role"] == expected, f"Message {i} has role {message['role']} but should be {expected}"
            assert isinstance(message["content"], str), "Content must be a string"
        return {"messages": messages}


class MMLU(Task):
    letters = ("A", "B", "C", "D")

    def __init__(self, data_dir, subset, split, **kwargs):
        super().__init__(**kwargs)
        assert subset in ["all"], f"subset {subset} must be all"
        assert split in ["auxiliary_train", "validation", "dev", "test"], f"split {split} must be auxiliary_train|validation|dev|test"
        self.subset, self.split = subset, split
        self.ds = load_hub_dataset(data_dir, "cais/mmlu", subset, split=split).shuffle(seed=42)

    @property
    def eval_type(self):
        return "categorical"

    def num_examples(self):
        return len(self.ds)

    def get_example(self, index):
        row = self.ds[index]
        assert len(row["choices"]) == 4, "MMLU should have 4 choices"
        return {
            "messages": [
                {"role": "user", "content": render_mc(row["question"], self.letters, row["choices"])},
                {"role": "assistant", "content": self.letters[row["answer"]]},
            ],
            "subject": row["subject"],
            "letters": self.letters,
        }

    def evaluate(self, conversation, assistant_response):
        assert assistant_response in self.letters, f"MMLU answer {assistant_response} is expected to be one of {self.letters}"
        return assistant_response == conversation["messages"][-1]["content"]


class ARC(Task):
    def __init__(self, data_dir, subset, split, **kwargs):
        super().__init__(**kwargs)
        assert subset in ["ARC-Easy", "ARC-Challenge"], "ARC subset must be ARC-Easy or ARC-Challenge"
        assert split in ["train", "validation", "test"], "ARC split must be train|validation|test"
        self.ds = load_hub_dataset(data_dir, "allenai/ai2_arc", subset, split=split).shuffle(seed=42)

    @property
    def eval_type(self):
        return "categorical"

    def num_examples(self):
        return len(self.ds)

    def get_example(self, index):
        row = self.ds[index]
        letters = row["choices"]["label"]
        assert row["answerKey"] in letters, f"ARC answer {row['answerKey']} must be one of {letters}"
        return {
            "messages": [
                {"role": "user", "content": render_mc(row["question"], letters, row["choices"]["text"])},
                {"role": "assistant", "content": row["answerKey"]},
            ],
            "letters": letters,
        }

    def evaluate(self, conversation, assistant_response):
        assert assistant_response in conversation["letters"], f"ARC answer {assistant_response} is expected to be one of {conversation['letters']}"
        return assistant_response == conversation["messages"][-1]["content"]


GSM_RE = re.compile(r"#### (\-?[0-9\.\,]+)")


def extract_answer(completion):
    """The number after '####', commas removed (the official GSM8K normalisation)."""
    match = GSM_RE.search(completion)
    if match:
        return match.group(1).strip().replace(",", "")
    return None


class GSM8K(Task):
    """Grade-school maths. Each worked answer's <<expression=result>> becomes a calculator call."""

    def __init__(self, data_dir, subset, split, **kwargs):
        super().__init__(**kwargs)
        assert subset in ["main", "socratic"], "GSM8K subset must be main|socratic"
        assert split in ["train", "test"], "GSM8K split must be train|test"
        self.ds = load_hub_dataset(data_dir, "openai/gsm8k", subset, split=split).shuffle(seed=42)

    @property
    def eval_type(self):
        return "generative"

    def num_examples(self):
        return len(self.ds)

    def get_example(self, index):
        row = self.ds[index]
        parts = []
        for part in re.split(r"(<<[^>]+>>)", row["answer"]):
            if part.startswith("<<") and part.endswith(">>"):
                inner = part[2:-2]
                expr, result = inner.rsplit("=", 1) if "=" in inner else (inner, "")
                parts.append({"type": "python", "text": expr})
                parts.append({"type": "python_output", "text": result})
            else:
                parts.append({"type": "text", "text": part})
        return {"messages": [{"role": "user", "content": row["question"]}, {"role": "assistant", "content": parts}]}

    def evaluate(self, conversation, assistant_response):
        assert isinstance(assistant_response, str), "Assuming simple string response for now"
        message = conversation["messages"][-1]
        assert message["role"] == "assistant", "Last message must be from the Assistant"
        assert isinstance(message["content"], list), "This is expected to be a list of parts"
        return int(extract_answer(assistant_response) == extract_answer(message["content"][-1]["text"]))

    def reward(self, conversation, assistant_response):
        return float(self.evaluate(conversation, assistant_response))


def extract_imports(prompt):
    """The import lines at the top of a HumanEval prompt."""
    imports = []
    for line in prompt.split("\n"):
        stripped = line.strip()
        if stripped.startswith("import ") or stripped.startswith("from "):
            imports.append(stripped)
        elif stripped and not stripped.startswith("#"):
            break
    return "\n".join(imports)


def extract_program(completion):
    """The first ```python block of a completion, or the whole completion if there is none."""
    matches = re.findall(r"```(?:python)?\s*\n(.*?)\n```", completion, re.DOTALL)
    return matches[0].strip() if matches else completion.strip()


class HumanEval(Task):
    """Write a function from its signature and docstring; it passes if the hidden tests pass."""

    def __init__(self, data_dir, **kwargs):
        super().__init__(**kwargs)
        self.ds = load_hub_dataset(data_dir, "openai/openai_humaneval", subset="openai_humaneval", split="test").shuffle(seed=42)

    @property
    def eval_type(self):
        return "generative"

    def num_examples(self):
        return len(self.ds)

    def get_example(self, index):
        row = self.ds[index]
        return {
            "messages": [
                {"role": "user", "content": row["prompt"]},
                {"role": "assistant", "content": f"{row['prompt']}\n{row['canonical_solution']}"},
            ],
            "entry_point": row["entry_point"],
            "test": row["test"],
        }

    def evaluate(self, conversation, completion):
        from track3.execution import execute_code

        program = (extract_imports(conversation["messages"][0]["content"]) + "\n\n" + extract_program(completion)
                   + "\n\n" + conversation["test"] + "\n" + f"check({conversation['entry_point']})")
        return execute_code(program).success


class UltraFeedback(Task):
    """Preference pairs: one prompt, a preferred and a dispreferred answer, rated by GPT-4.

    UltraFeedback binarized (the data Zephyr's DPO used): ``train_prefs`` has about
    61K pairs, ``test_prefs`` 2K. Pairs whose two answers got the same score are
    dropped, since they say nothing about which is better. Each example is
    ``{"chosen": conversation, "rejected": conversation}``.
    """

    def __init__(self, data_dir, split, **kwargs):
        super().__init__(**kwargs)
        assert split in ["train_prefs", "test_prefs"], "UltraFeedback split must be train_prefs|test_prefs"
        ds = load_hub_dataset(data_dir, "HuggingFaceH4/ultrafeedback_binarized", "default", split=split).shuffle(seed=42)
        chosen, rejected = ds.table["score_chosen"].to_pylist(), ds.table["score_rejected"].to_pylist()
        self.ds = ds
        self.rows = [i for i in range(len(ds)) if chosen[int(ds.permutation[i])] > rejected[int(ds.permutation[i])]]

    def num_examples(self):
        return len(self.rows)

    def get_example(self, index):
        row = self.ds[self.rows[index]]
        for side in ("chosen", "rejected"):
            roles = [m["role"] for m in row[side]]
            assert roles == ["user", "assistant"], f"expected one user turn and one answer, got {roles}"
        return {"chosen": {"messages": row["chosen"]}, "rejected": {"messages": row["rejected"]}, "prompt": row["prompt"]}
