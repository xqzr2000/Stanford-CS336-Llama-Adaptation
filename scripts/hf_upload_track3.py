"""Upload Track 3's two chat models to Hugging Face, from the export folders on your machine.

    python3 -m pip install --user -U huggingface_hub
    python3 scripts/hf_upload_track3.py --sft ~/Downloads/sft-d24 --dpo ~/Downloads/dpo-d24 --check-only
    python3 scripts/hf_upload_track3.py --sft ~/Downloads/sft-d24 --dpo ~/Downloads/dpo-d24            # private
    python3 scripts/hf_upload_track3.py --sft ~/Downloads/sft-d24 --dpo ~/Downloads/dpo-d24 --public   # public

For each folder it first checks the export: `export.json` names the right run and kind, and the
SHA-256 of `model.pt` matches both `export.json` and the hash recorded here. Then it creates the
repository (private unless `--public`), uploads the folder (all but the export's short README.md),
and uploads the model card from docs/huggingface/ as the repository's README.md. Running it again
is safe: unchanged files are skipped.

The first run asks for a Hugging Face token with write access (huggingface.co/settings/tokens):
you type it into your own terminal, and huggingface_hub keeps it in ~/.cache/huggingface. This
script never prints or stores it. An existing private repository stays private if you leave out
`--public`; to make it public, run again with `--public` or change it in the repository's settings.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

USER = "xqzr200"  # the Hugging Face account (GitHub is xqzr2000)
CARDS = Path(__file__).resolve().parents[1] / "docs" / "huggingface"
MODELS = {
    "sft": {"repo": f"{USER}/Llama-CS336-Track3-1.4B-SFT", "kind": "sft", "step": 466, "run": "sft-d24",
            "sha256": "d4de2f98333563905bec1e96617354661b7c24956ce714ca2cf2af157de277f6"},
    "dpo": {"repo": f"{USER}/Llama-CS336-Track3-1.4B-DPO", "kind": "dpo", "step": 312, "run": "dpo-d24",
            "sha256": "7415d1164d93d4b20ed0511205a202005e748fc9dacbb3235c9d6f7a8a3a1ef7"},
}
NEEDED = ["model.pt", "config.json", "export.json", "tokenizer/tokenizer.json", "tokenizer/tokenizer_meta.json"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def check(name: str, folder: Path) -> list[str]:
    """Problems with an export folder (an empty list means it is the one recorded here)."""
    m, problems = MODELS[name], []
    missing = [f for f in NEEDED if not (folder / f).is_file()]
    if missing:
        return [f"{folder}: missing {', '.join(missing)}"]
    rec = json.loads((folder / "export.json").read_text())
    if rec.get("kind") != m["kind"] or rec.get("step") != m["step"] or m["run"] not in rec.get("source", ""):
        problems.append(f"{folder}: export.json is {rec.get('kind')} step {rec.get('step')} from {rec.get('source')}, "
                        f"expected {m['kind']} step {m['step']} from {m['run']}")
    if rec.get("model_sha256") != m["sha256"]:
        problems.append(f"{folder}: export.json's SHA-256 differs from the recorded one")
    print(f"[{name}] hashing {folder / 'model.pt'} ...", flush=True)
    if sha256(folder / "model.pt") != m["sha256"]:
        problems.append(f"{folder}: model.pt's SHA-256 differs from the recorded one; download it again")
    return problems


def upload(name: str, folder: Path, public: bool) -> None:
    from huggingface_hub import HfApi, get_token, login

    if get_token() is None:
        login()  # asks for the token in this terminal
    api, m = HfApi(), MODELS[name]
    card = CARDS / f"{m['repo'].split('/')[1]}.md"
    api.create_repo(m["repo"], repo_type="model", private=not public, exist_ok=True)
    if public:  # also makes an existing private repository public
        try:
            api.update_repo_settings(m["repo"], private=False)
        except AttributeError:  # an older huggingface_hub (Python 3.9): new repositories are public already
            print(f"[{name}] if {m['repo']} existed as private, make it public in its settings", flush=True)
    print(f"[{name}] uploading {folder} to {m['repo']} (about 2.8 GB) ...", flush=True)
    api.upload_folder(repo_id=m["repo"], folder_path=str(folder), ignore_patterns=["README.md", ".DS_Store", "*.tar*"],
                      commit_message=f"{m['run']} step {m['step']}, float16 export")
    api.upload_file(repo_id=m["repo"], path_or_fileobj=str(card), path_in_repo="README.md",
                    commit_message="Model card")
    print(f"[{name}] done: https://huggingface.co/{m['repo']}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--sft", type=Path, help="the sft-d24 export folder")
    p.add_argument("--dpo", type=Path, help="the dpo-d24 export folder")
    p.add_argument("--public", action="store_true", help="make the repositories public (default: private)")
    p.add_argument("--check-only", action="store_true", help="check the folders and stop")
    args = p.parse_args()
    folders = {n: f.expanduser() for n, f in (("sft", args.sft), ("dpo", args.dpo)) if f is not None}
    if not folders:
        p.error("give --sft and/or --dpo")
    problems = [msg for n, f in folders.items() for msg in check(n, f)]
    if problems:
        print("\n".join(["Not uploading:", *problems]))
        sys.exit(1)
    print("all checks passed")
    if args.check_only:
        return
    for n, f in folders.items():
        upload(n, f, args.public)


if __name__ == "__main__":
    main()
