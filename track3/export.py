"""Export a chat model for a T4: FP16 weights, the config, the tokenizer and a model card.

A T4 (Colab's free GPU) has fast float16 but no fast bfloat16, so the export stores
every weight in float16 and sets ``compute_dtype`` to float16. Half the size of the
float32 training weights (about 2.8 GB at depth 24). ``load_exported`` builds the
model from the export, already in float16, for chatting (track3/chat.py).

    python -m track3.export --checkpoint RUN/checkpoints --tokenizer DIR --out DIR

Track 3's weights are released under CC BY-NC 4.0, because the base model was
trained on NVIDIA's ClimbMix (docs/Plan.md, "Data licence"); the model card says so.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch

from track3.atomic import atomic_path, read_json, sha256_file, write_json_atomic
from track3.checkpoint import resolve
from track3.model import GPTConfig, build_model

CARD = """# Track 3 chat model ({kind}, step {step})

A ~{params:.2f}B-parameter GPT-style model from the Stanford-CS336-Llama-Adaptation project,
Track 3: pretrained from random weights on NVIDIA's ClimbMix, then fine-tuned into a chat
model ({kind}). Exported in float16 for inference on a T4.

- **Licence:** CC BY-NC 4.0 (non-commercial), because the pretraining data, NVIDIA
  ClimbMix (`nvidia/Nemotron-ClimbMix`, via `karpathy/climbmix-400b-shuffle`), is CC BY-NC 4.0.
  Fine-tuning data: SmolTalk (Apache 2.0), MMLU (MIT), GSM8K (MIT), UltraFeedback binarized (MIT).
- **Architecture and recipe:** nanochat's (MIT), reimplemented; see the repository's docs/Plan.md.
- **Expectations:** GPT-2-XL-level capability: fluent text and some knowledge, unreliable facts,
  little reasoning. Not for anything that matters.

Files: `model.pt` (float16 state dict), `config.json` (GPTConfig), `tokenizer/`, `export.json`
(source checkpoint, SHA-256 of `model.pt`).
"""


def export(checkpoint_dir, tokenizer_dir, out_dir) -> Path:
    src = resolve(checkpoint_dir)
    meta = read_json(src / "meta.json")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    state = torch.load(src / "model.pt", map_location="cpu", weights_only=True)
    half = {k: v.to(torch.float16) if v.is_floating_point() else v for k, v in state.items()}
    with atomic_path(out / "model.pt") as p:
        torch.save(half, p)
    config = {**meta["config"], "compute_dtype": "float16"}
    write_json_atomic(out / "config.json", config)
    tok_out = out / "tokenizer"
    tok_out.mkdir(exist_ok=True)
    for name in ("tokenizer.json", "tokenizer_meta.json"):
        shutil.copy2(Path(tokenizer_dir) / name, tok_out / name)
    params = sum(v.numel() for v in half.values()) / 1e9
    kind = meta.get("kind", "base")
    (out / "README.md").write_text(CARD.format(kind=kind, step=meta["step"], params=params))
    write_json_atomic(out / "export.json", {"source": str(src), "step": meta["step"], "kind": kind,
                                            "model_sha256": sha256_file(out / "model.pt"), "parameters": int(params * 1e9)})
    return out


def load_exported(export_dir, device="cuda", attention_backend: str = "sdpa"):
    """(model in float16, tokenizer) from an export directory."""
    from track3.tokenizer import Track3Tokenizer

    d = Path(export_dir)
    rec = read_json(d / "export.json")
    if sha256_file(d / "model.pt") != rec["model_sha256"]:
        raise RuntimeError(f"{d / 'model.pt'} differs from export.json's SHA-256")
    model = build_model(GPTConfig(**read_json(d / "config.json")), device=device, seed=None,
                        attention_backend=attention_backend)
    model.to(torch.float16)  # RoPE tables too: the forward pass computes in float16 anyway
    model.load_state_dict(torch.load(d / "model.pt", map_location=device, weights_only=True))
    return model.eval(), Track3Tokenizer.load(d / "tokenizer")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a Track 3 checkpoint in float16")
    parser.add_argument("--checkpoint", required=True, help="a step_* directory, or a run's checkpoints/")
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = export(args.checkpoint, args.tokenizer, args.out)
    print(f"exported to {out}: {read_json(out / 'export.json')}")


if __name__ == "__main__":
    main()
