---
license: cc-by-nc-4.0
language:
- en
library_name: pytorch
pipeline_tag: text-generation
tags:
- nanochat
- cs336
- chat
- dpo
datasets:
- nvidia/Nemotron-ClimbMix
- HuggingFaceTB/smol-smoltalk
- cais/mmlu
- openai/gsm8k
- HuggingFaceH4/ultrafeedback_binarized
---

# Llama-CS336-Track3-1.4B-DPO

The DPO version of [`xqzr200/Llama-CS336-Track3-1.4B-SFT`](https://huggingface.co/xqzr200/Llama-CS336-Track3-1.4B-SFT), from a learning project, [Stanford-CS336-Llama-Adaptation](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation) (Track 3): a 1.38B-parameter model pretrained from random weights on 6.93B tokens of ClimbMix, fine-tuned on conversations (SFT), then trained with DPO on 20,000 UltraFeedback preference pairs. **It learned the preferences but scored a little lower than the SFT model on ChatCORE, so the SFT model is the project's chat model of record;** this one is released for comparison.

## Try it

The easiest way is the chat notebook, on a free Colab T4: [`notebooks/Track3_Chat.ipynb`](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/blob/main/notebooks/Track3_Chat.ipynb) ([open in Colab](https://colab.research.google.com/github/xqzr2000/Stanford-CS336-Llama-Adaptation/blob/main/notebooks/Track3_Chat.ipynb)). It downloads this repository, checks the SHA-256 of `model.pt` and lets you talk to the model.

The model is not a `transformers` model: it is the project's own PyTorch code (`track3/`, MIT), which builds the architecture from `config.json` and loads the float16 weights. By hand, on a GPU with float16 (a T4 is enough; about 2.8 GB of memory):

```python
# git clone https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation.git  and put it on sys.path; pip install tokenizers==0.23.3 huggingface_hub
from huggingface_hub import snapshot_download
from track3.export import load_exported
from track3.chat import Chat

model, tok = load_exported(snapshot_download("xqzr200/Llama-CS336-Track3-1.4B-DPO"), device="cuda")  # checks the SHA-256 first
chat = Chat(model, tok)
print(chat.ask("Why is the sky blue?", max_tokens=512))
print(chat.ask("And why are sunsets red?", max_tokens=512))   # the conversation continues
```

Answers are sampled: temperature 0.6, top-k 50, and a fixed seed (42) unless you pass `seed=`.

## How it was made

| Stage | Data | Steps | Result |
| --- | --- | --- | --- |
| Pretraining (`full-d24`) | 6,933,184,512 ClimbMix tokens, 32,768-entry tokenizer | 6,612 × 1,048,576 tokens, 2.46 h on 8×H100 | **CORE 0.2584** (GPT-2 XL: 0.256525), 0.6998 validation bits per byte |
| SFT (`sft-d24`) | nanochat's mix: smol-smoltalk, MMLU auxiliary train, GSM8K train; 789,759 conversations, one pass | 466 | validation 0.2693 bits per byte |
| DPO (`dpo-d24`) | 20,000 pairs from UltraFeedback binarized `train_prefs`, β 0.1 | 312 × 64 pairs | validation DPO loss 0.6931 → 0.5479; chosen answer preferred on 70.6% of 500 held-out pairs |

Architecture: nanochat's depth-24 GPT (24 layers, model width 1,536, rotary positions, value embeddings, sliding-window attention), 1,384,122,122 parameters of which 729,810,624 do the scaling work, context 2,048 tokens. Training: Muon and AdamW, bfloat16, FlashAttention-3. Everything is in the repository: [plan](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/blob/main/docs/Plan.md), [runbook](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/blob/main/docs/Runbook.md), [learning log](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/blob/main/docs/Learning-Progress.md).

## Evaluation

ChatCORE (nanochat's chat benchmark), 500 problems per task (HumanEval has 164), the same setting for both models:

| Task | **SFT** | **DPO (this model)** |
| --- | --- | --- |
| ARC-Easy | 60.8% | 60.6% |
| ARC-Challenge | 47.2% | 45.8% |
| MMLU | 34.2% | 35.4% |
| GSM8K | 4.2% | 1.4% |
| HumanEval | 11.0% | 11.0% |
| **ChatCORE** | **0.2096** | 0.2029 |

With 500 questions per task, differences of about 3 points are within noise; GSM8K's drop after DPO (21 → 7 of 500) is the one clear difference. The base model, which has never seen a conversation, scores about 0.

## Files

| File | What |
| --- | --- |
| `model.pt` | float16 state dict, SHA-256 `7415d1164d93d4b20ed0511205a202005e748fc9dacbb3235c9d6f7a8a3a1ef7` |
| `config.json` | the architecture (`GPTConfig`) |
| `tokenizer/` | the 32,768-entry BPE tokenizer and its special tokens |
| `export.json` | the source checkpoint (`dpo-d24`, step 312), parameter count and the SHA-256 above |

## Limitations

This is a learning project's model at GPT-2-XL level, trained in a few hours on one rented 8×H100 node. Expect fluent, well-organised answers that are often wrong:

- **Facts:** confident errors in names, dates and places (see the [transcripts](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/blob/main/notebooks/Track3_Chat_Transcripts_2026-12-20.md)).
- **Arithmetic and reasoning:** GSM8K is near zero; it rarely uses its calculator tool.
- **Instructions:** it ignores constraints such as length ("a four-line poem").
- **Safety:** no safety training beyond what the fine-tuning data contains, and no output filtering. It can produce wrong, biased or harmful text.

Not for anything that matters: research, learning and curiosity only.

## Licence and credits

**Weights: [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), non-commercial.** The base model was pretrained on NVIDIA's [ClimbMix](https://huggingface.co/datasets/nvidia/Nemotron-ClimbMix) (via nanochat's repack [`karpathy/climbmix-400b-shuffle`](https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle)), which NVIDIA releases under CC BY-NC 4.0 "for research and development only". Whether a dataset's licence reaches a model trained on it is not settled; this release takes the cautious reading ([why](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/blob/main/docs/Plan.md#data-licence)). The code is MIT.

**Built with Llama.** Part of the fine-tuning data, SmolTalk's Smol-Magpie-Ultra, was generated by Meta's Llama 3.1 405B Instruct. The Llama 3.1 Community License asks that a model trained on Llama outputs and then distributed include "Llama" at the beginning of its name, which is why this model's name starts with it. Llama 3.1 is licensed under the Llama 3.1 Community License, Copyright © Meta Platforms, Inc. All Rights Reserved. This model is not made or endorsed by Meta, and it does not contain Llama weights or use Llama's architecture.

Credits:
- **Recipe:** Andrej Karpathy's [nanochat](https://github.com/karpathy/nanochat) (MIT), written again in this project's code and checked against nanochat commit `92d63d4`.
- **Pretraining data:** NVIDIA ClimbMix (CC BY-NC 4.0).
- **Fine-tuning data:** [smol-smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk) (Apache 2.0), [MMLU](https://huggingface.co/datasets/cais/mmlu) auxiliary train (MIT), [GSM8K](https://huggingface.co/datasets/openai/gsm8k) (MIT); DPO: [UltraFeedback binarized](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized) (MIT), whose answers come from 17 models including GPT-4, GPT-3.5 Turbo and Bard, with GPT-4's ratings. Those providers' terms bind their own users; whether they reach a model trained on the data is unsettled, one more reason this release is non-commercial.
- **Evaluation:** the DCLM CORE suite (via nanochat), ARC, MMLU, GSM8K and HumanEval.
