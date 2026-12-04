"""Check the released FineWeb-Edu Llama 124M models yourself, on any CPU.

    uv run --extra cpu python scripts/verify_release.py            # the final model (10B tokens)
    uv run --extra cpu python scripts/verify_release.py --stage1   # the Stage 1 model (3B tokens)
    uv run --extra cpu python scripts/verify_release.py --sst5     # the SST-5 sentiment classifier
    # or, with torch, numpy and tokenizers installed:
    python scripts/verify_release.py [--stage1 | --sst5]

It downloads the release (about 270 MB: `fineweb-edu-124m-v1`, or `fineweb-edu-124m-stage1-v1` plus
the validation split from `fineweb-edu-124m-v1`), checks every file against its checksum, loads the
weights safely (`weights_only=True`) into the model class used in training, and recomputes the
validation loss on the training run's 512 fixed validation windows. The training run logged 2.9936
for the final model and 3.1359 for the Stage 1 model; a CPU in fp32 should land within 0.01. All
512 windows take about 10 minutes on two CPU cores; `--windows 64` gives a quick, rougher check.

`--sst5` checks the SST-5 classifier fine-tuned from the final model (`fineweb-edu-124m-sst5-v1`, built by
CS336_Colab/FineWebEdu/CS336_FineWebEdu_Llama124M_SST5_Finetuning.ipynb): it downloads the release (and, for
a LoRA or linear-probe classifier, the final model it builds on), checks the checksums, loads everything with
`weights_only=True`, downloads the SST-5 test split at the pinned revision from Hugging Face, and recomputes
the test accuracy in fp32. The model card's accuracy was measured on a GPU, so a few of the 2,210 predictions
may differ; the check allows one point.
"""
import argparse
import hashlib
import json
import math
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

RELEASE_BASE = 'https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/releases/download'
RELEASES = {
    'final': {'tag': 'fineweb-edu-124m-v1', 'weights': 'cs336-llama124m-final-fp16.pt',
              'files': ['SHA256SUMS.txt', 'model.json', 'tokenizer.json', 'valid.u16']},
    'stage1': {'tag': 'fineweb-edu-124m-stage1-v1', 'weights': 'cs336-llama124m-2.5B-fp16.pt',
               'files': ['SHA256SUMS.txt', 'model.json', 'tokenizer.json']},
}
SST5_TAG = 'fineweb-edu-124m-sst5-v1'
SST5_TEST_URL = ('https://huggingface.co/datasets/SetFit/sst5/resolve/'
                 'e51bdcd8cd3a30da231967c1a249ba59361279a3/test.jsonl')   # pinned, as in the notebook
SST5_TEST_SIZE = 2210
SST5_TOLERANCE = 0.01   # accuracy: the card was measured on a GPU, this check runs fp32 on a CPU
VALID_TAG = 'fineweb-edu-124m-v1'   # the tokenized validation split is published once, with the final model
VALID_SHA256 = '687729598f33056df1a2c3de3c0ea1dc759863f743fb89c9b2f1ee72251fe292'
SEED = 336            # the training seed; validation windows use SEED + 1
VAL_WINDOWS = 512     # the training run's fixed validation windows
TOLERANCE = 0.01      # nats: fp16 weights and fp32 CPU math vs bf16 training


# ---- The training notebook's model, with the same parameter names ----

class RMSNorm(nn.Module):
    def __init__(self, width, eps):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.eps) * self.weight).to(x.dtype)


def rope_tables(head_dim, context, theta):
    inv_freq = 1.0 / theta ** (torch.arange(0, head_dim, 2).float() / head_dim)
    angles = torch.outer(torch.arange(context).float(), inv_freq)
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin):
    # Rotates adjacent pairs (0,1), (2,3), … as in Llama 2.
    xf = x.float().unflatten(-1, (-1, 2))
    even, odd = xf[..., 0], xf[..., 1]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.heads, self.kv_heads = c['query_heads'], c['kv_heads']
        self.head_dim = c['width'] // self.heads
        self.wq = nn.Linear(c['width'], self.heads * self.head_dim, bias=False)
        self.wk = nn.Linear(c['width'], self.kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(c['width'], self.kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(self.heads * self.head_dim, c['width'], bias=False)

    def forward(self, x, cos, sin):
        b, t, _ = x.shape
        q = self.wq(x).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        r = self.heads // self.kv_heads
        y = F.scaled_dot_product_attention(q, k.repeat_interleave(r, 1), v.repeat_interleave(r, 1), is_causal=True)
        return self.wo(y.transpose(1, 2).reshape(b, t, -1))


class FeedForward(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.w1 = nn.Linear(c['width'], c['ffn_width'], bias=False)  # gate
        self.w3 = nn.Linear(c['width'], c['ffn_width'], bias=False)  # up
        self.w2 = nn.Linear(c['ffn_width'], c['width'], bias=False)  # down

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.attention_norm = RMSNorm(c['width'], c['norm_eps'])
        self.attention = Attention(c)
        self.ffn_norm = RMSNorm(c['width'], c['norm_eps'])
        self.feed_forward = FeedForward(c)

    def forward(self, x, cos, sin):
        x = x + self.attention(self.attention_norm(x), cos, sin)
        return x + self.feed_forward(self.ffn_norm(x))


class Llama(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.tok_embeddings = nn.Embedding(c['vocab_size'], c['width'])
        self.layers = nn.ModuleList(Block(c) for _ in range(c['layers']))
        self.norm = RMSNorm(c['width'], c['norm_eps'])
        self.output = nn.Linear(c['width'], c['vocab_size'], bias=False)
        cos, sin = rope_tables(c['width'] // c['query_heads'], c['context'], c['rope_theta'])
        self.register_buffer('rope_cos', cos, persistent=False)
        self.register_buffer('rope_sin', sin, persistent=False)

    def hidden(self, ids):
        t = ids.shape[1]
        x = self.tok_embeddings(ids)
        for layer in self.layers:
            x = layer(x, self.rope_cos[:t], self.rope_sin[:t])
        return self.norm(x)

    def forward(self, ids):
        return self.output(self.hidden(ids))


class LoRALinear(nn.Module):
    # The notebook's adapter: a frozen projection plus (alpha / rank) * B A x, on the whole output.
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base, self.scale = base, alpha / rank
        self.A = nn.ParameterList([nn.Parameter(torch.zeros(rank, base.in_features))])
        self.B = nn.ParameterList([nn.Parameter(torch.zeros(base.out_features, rank))])

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.A[0]), self.B[0]) * self.scale


# ---- Steps ----

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def download(folder, release):
    folder.mkdir(parents=True, exist_ok=True)
    wanted = [(release['tag'], name) for name in release['files'] + [release['weights']]]
    if 'valid.u16' not in release['files']:
        wanted.append((VALID_TAG, 'valid.u16'))
    for tag, name in wanted:
        path = folder / name
        if path.is_file():
            print(f'  {name}: already downloaded')
            continue
        print(f'  {tag}/{name}: downloading…', flush=True)
        partial = path.with_name(name + '.partial')
        urllib.request.urlretrieve(f'{RELEASE_BASE}/{tag}/{name}', partial)
        partial.rename(path)


def check_hashes(folder):
    expected = {}
    for line in (folder / 'SHA256SUMS.txt').read_text().splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            expected[name.lstrip('*')] = digest
    ok = True
    expected.setdefault('valid.u16', VALID_SHA256)   # the Stage 1 release reuses the final model's split
    for name, digest in expected.items():
        match = sha256(folder / name) == digest
        ok &= match
        print(f'  {name}: {"OK" if match else "MISMATCH"}')
    return ok


def fetch(url, path):
    if path.is_file():
        print(f'  {path.name}: already downloaded')
        return
    print(f'  {url.split("/")[-1]}: downloading…', flush=True)
    partial = path.with_name(path.name + '.partial')
    urllib.request.urlretrieve(url, partial)
    partial.rename(path)


def verify_sst5(args):
    folder = args.dir or Path(f'release_{SST5_TAG}')
    folder.mkdir(parents=True, exist_ok=True)
    failures = []
    print(f'1. Release files in {folder}/')
    if not args.no_download:
        try:
            fetch(f'{RELEASE_BASE}/{SST5_TAG}/SHA256SUMS.txt', folder / 'SHA256SUMS.txt')
        except urllib.error.HTTPError as e:
            sys.exit(f'{SST5_TAG} is not available ({e}): the classifier has not been published yet.')
        for line in (folder / 'SHA256SUMS.txt').read_text().splitlines():
            if line.strip():
                fetch(f'{RELEASE_BASE}/{SST5_TAG}/{line.split(maxsplit=1)[1].lstrip("*")}',
                      folder / line.split(maxsplit=1)[1].lstrip('*'))
    card = json.loads((folder / 'model.json').read_text())
    base = card['base_model']
    if base['needed'] and not args.no_download:
        fetch(f"{RELEASE_BASE}/{base['release']}/{base['file']}", folder / base['file'])
    print('2. Checksums (SHA256SUMS.txt, and the final model from its own release)')
    expected = {}
    for line in (folder / 'SHA256SUMS.txt').read_text().splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            expected[name.lstrip('*')] = digest
    if base['needed']:
        expected[base['file']] = base['sha256']
    ok = True
    for name, digest in expected.items():
        match = sha256(folder / name) == digest
        ok &= match
        print(f'  {name}: {"OK" if match else "MISMATCH"}')
    if not ok:
        sys.exit('A file does not match its checksum; delete it and run again to re-download.')

    print('3. Classifier')
    payload = torch.load(folder / card['files']['weights'], map_location='cpu', weights_only=True)
    if payload.get('format') != 'cs336-sst5-classifier-v1':
        sys.exit(f"Unknown classifier format: {payload.get('format')}")
    model = Llama(payload['config'])
    state = payload['state_dict']
    if state is None:
        state = torch.load(folder / base['file'], map_location='cpu', weights_only=True)['state_dict']
    model.load_state_dict({k: v.float() for k, v in state.items()}, strict=True)
    if payload['method'] == 'lora':
        lora = payload['lora']
        for layer in model.layers:
            for name in lora['targets']:
                setattr(layer.attention, name, LoRALinear(getattr(layer.attention, name), lora['rank'], lora['alpha']))
        named = dict(model.named_parameters())
        adapters = {k for k in named if '.A.' in k or '.B.' in k}
        if set(lora['state']) != adapters:
            sys.exit('The LoRA state does not match the model.')
        with torch.no_grad():
            for k, v in lora['state'].items():
                named[k].copy_(v.float())
    head = nn.Linear(payload['config']['width'], len(payload['labels']))
    with torch.no_grad():
        head.weight.copy_(payload['head']['weight'].float())
        head.bias.copy_(payload['head']['bias'].float())
    model.eval()
    tok_sha = sha256(folder / 'tokenizer.json')
    if tok_sha != card['tokenizer_sha256']:
        failures.append('tokenizer hash differs from the model card')
    tokenizer = Tokenizer.from_file(str(folder / 'tokenizer.json'))
    eos = tokenizer.token_to_id('<|endoftext|>')
    print(f"  {card['method']} on {base['file']} ({base['release']}): lr {card['learning_rate']:g}, seed {card['seed']}, "
          f"epoch {card['epoch']}; loaded with weights_only=True and strict=True")

    def classify(texts):
        rows = [[eos] + tokenizer.encode(t).ids[:payload['max_tokens'] - 2] + [eos] for t in texts]
        order = sorted(range(len(rows)), key=lambda i: len(rows[i]))
        preds = [0] * len(rows)
        with torch.no_grad():
            for i in range(0, len(order), 32):
                idx = order[i:i + 32]
                lengths = torch.tensor([len(rows[j]) for j in idx])
                ids = torch.full((len(idx), int(lengths.max())), eos, dtype=torch.long)
                for k, j in enumerate(idx):
                    ids[k, :len(rows[j])] = torch.tensor(rows[j])
                pooled = model.hidden(ids)[torch.arange(len(idx)), lengths - 1]
                for j, p in zip(idx, head(pooled).argmax(-1).tolist()):
                    preds[j] = p
        return preds

    print('4. SST-5 test accuracy, fp32 on this CPU')
    test_path = folder / 'sst5_test.jsonl'
    if not args.no_download:
        fetch(SST5_TEST_URL, test_path)
    test = [json.loads(line) for line in test_path.read_text(encoding='utf-8').splitlines() if line.strip()]
    if len(test) != SST5_TEST_SIZE:
        failures.append(f'the test split has {len(test):,} sentences, expected {SST5_TEST_SIZE:,}')
    t0 = time.time()
    preds = classify([r['text'] for r in test])
    accuracy = sum(p == int(r['label']) for p, r in zip(preds, test)) / len(test)
    logged = card['test_accuracy']
    print(f'  test accuracy {accuracy:.2%} ({len(test):,} sentences, {time.time() - t0:.0f} s) vs {logged:.2%} '
          f'in the model card: a difference of {round(abs(accuracy - logged) * len(test))} sentences')
    if abs(accuracy - logged) > SST5_TOLERANCE:
        failures.append(f'test accuracy {accuracy:.2%} is more than {SST5_TOLERANCE:.0%} from the card\'s {logged:.2%}')

    print('5. A few sentences')
    examples = ['A charming, well-acted story.', 'The plot drags in the middle.', 'A tedious, joyless slog.']
    for text, p in zip(examples, classify(examples)):
        print(f'  {payload["labels"][p]:<13} {text}')
    if failures:
        sys.exit('FAILED: ' + '; '.join(failures))
    print('\nAll checks passed.')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--stage1', action='store_true',
                        help='check the Stage 1 model (2.5B branch, 3B tokens) instead of the final model')
    parser.add_argument('--sst5', action='store_true',
                        help='check the SST-5 classifier fine-tuned from the final model')
    parser.add_argument('--dir', type=Path, default=None,
                        help='where the release files are (downloaded there if missing; '
                             'default: release_<tag>/)')
    parser.add_argument('--windows', type=int, default=VAL_WINDOWS,
                        help='how many of the 512 validation windows to score (default: all)')
    parser.add_argument('--no-download', action='store_true', help='use the files already in --dir')
    args = parser.parse_args()
    if args.sst5:
        return verify_sst5(args)
    release = RELEASES['stage1' if args.stage1 else 'final']
    args.dir = args.dir or Path(f"release_{release['tag']}")
    failures = []

    print(f'1. Release files in {args.dir}/')
    if not args.no_download:
        download(args.dir, release)
    print('2. Checksums (SHA256SUMS.txt)')
    if not check_hashes(args.dir):
        sys.exit('A file does not match SHA256SUMS.txt; delete it and run again to re-download.')

    print('3. Weights and tokenizer')
    payload = torch.load(args.dir / release['weights'], map_location='cpu', weights_only=True)
    card = json.loads((args.dir / 'model.json').read_text())
    model = Llama(payload['config'])
    model.load_state_dict({k: v.float() for k, v in payload['state_dict'].items()}, strict=True)
    model.eval()
    params = sum(p.numel() for p in model.parameters())
    print(f"  {payload['name']}: step {payload['step']:,}, {payload['tokens']:,} training tokens, "
          f"{params:,} parameters, loaded with weights_only=True and strict=True")
    if params != card['parameters']:
        failures.append(f'parameter count {params:,} != model card {card["parameters"]:,}')
    tok_sha = sha256(args.dir / 'tokenizer.json')
    print(f'  tokenizer SHA-256 {tok_sha[:16]}… {"matches" if tok_sha == card["tokenizer_sha256"] else "DOES NOT match"} the model card')
    if tok_sha != card['tokenizer_sha256']:
        failures.append('tokenizer hash differs from the model card')
    tokenizer = Tokenizer.from_file(str(args.dir / 'tokenizer.json'))

    print('4. Validation loss on the training run\'s fixed windows')
    valid = np.memmap(args.dir / 'valid.u16', dtype=np.uint16, mode='r')
    context = payload['config']['context']
    starts = torch.randint(len(valid) - context - 1, (VAL_WINDOWS,),
                           generator=torch.Generator().manual_seed(SEED + 1)).numpy()[:args.windows]
    offsets = np.arange(context + 1)
    losses, t0 = [], time.time()
    with torch.no_grad():
        for i in range(0, len(starts), 4):
            ids = torch.from_numpy(np.asarray(valid[starts[i:i + 4, None] + offsets]).astype(np.int64))
            logits = model(ids[:, :-1])
            loss = F.cross_entropy(logits.flatten(0, 1), ids[:, 1:].flatten(), reduction='none')
            losses += loss.view(len(ids), -1).mean(1).tolist()
            if len(losses) % 64 == 0 or len(losses) == len(starts):
                eta = (time.time() - t0) / len(losses) * (len(starts) - len(losses))
                print(f'  {len(losses):>3}/{len(starts)} windows: running mean {np.mean(losses):.4f} '
                      f'({eta / 60:.0f} min left)', flush=True)
    val = float(np.mean(losses))
    logged = card['val_loss']
    print(f'  validation loss {val:.4f} (perplexity {math.exp(val):.2f}) vs {logged:.4f} logged in training')
    if args.windows == VAL_WINDOWS and abs(val - logged) > TOLERANCE:
        failures.append(f'validation loss {val:.4f} is more than {TOLERANCE} from the logged {logged:.4f}')

    print('5. A greedy continuation')
    ids = tokenizer.encode('The water cycle begins when').ids
    with torch.no_grad():
        for _ in range(40):
            ids.append(int(model(torch.tensor([ids]))[0, -1].argmax()))
    print(f'  {tokenizer.decode(ids)!r}')

    if failures:
        sys.exit('FAILED: ' + '; '.join(failures))
    note = '' if args.windows == VAL_WINDOWS else f' (on {args.windows} of 512 windows; run without --windows for the exact check)'
    print(f'\nAll checks passed{note}.')


if __name__ == '__main__':
    main()
