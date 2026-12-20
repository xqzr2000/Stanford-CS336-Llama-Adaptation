"""Track 3's model: a decoder-only Transformer in nanochat's modern recipe.

Written for this project, piece by piece, with nanochat (github.com/karpathy/nanochat,
MIT, commit 92d63d4) as the reference for every choice and number. The pieces, in
the order a token meets them:

    token embedding -> RMSNorm -> smear (mix in the previous token's embedding)
    for each layer:
        x = resid_lambda * x + x0_lambda * x0          (learned per-layer scalars)
        x = x + attention(norm(x))                     (RoPE, QK-norm, sliding windows,
                                                         value embeddings on alternate layers,
                                                         optional per-head output gate)
        x = x + MLP(norm(x))                           (ReLU squared, 4x wide)
    x = x - backout_lambda * (x at the middle layer)
    RMSNorm -> untied output head -> logits soft-capped at +-15 -> cross-entropy

There are no biases, and RMSNorm has no learned scale. One number, the depth, sets
the whole shape (``config_for_depth``): width = 64 x depth, rounded to whole
128-wide heads. Depth 24, the full-run target, gives width 1,536 and 12 heads.

What is ours rather than nanochat's: the optional per-head output gate
(``head_gate``, off by default), from ApexLM, which the Phase 4 rehearsal tests
(docs/Track3-Research.md); an attention backend switch, so the CPU tests use
PyTorch's reference attention; and ``compute_dtype`` as a config field.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from track3.attention import cached_attention, causal_attention

VE_GATE_CHANNELS = 12  # value-embedding gates read the first 12 channels of x, as in nanochat
SMEAR_GATE_CHANNELS = 24
LOGIT_SOFTCAP = 15.0
ROPE_BASE = 100_000
QK_SCALE = 1.2  # applied to both q and k after QK-norm: sharper attention, as in nanochat


@dataclass
class GPTConfig:
    sequence_len: int = 2048
    vocab_size: int = 32768
    n_layer: int = 12
    n_head: int = 6  # query heads
    n_kv_head: int = 6  # key/value heads; fewer than n_head means grouped-query attention
    n_embd: int = 768
    # Sliding-window pattern, tiled over the layers: L = full context, S = a quarter
    # of it (rounded up to 128). The last layer always gets full context.
    window_pattern: str = "SSSL"
    head_gate: bool = False  # ApexLM's per-head output gate; tested in the Phase 4 rehearsal
    compute_dtype: str = "bfloat16"  # activations and matmuls; the weights stay in float32

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head

    @property
    def dtype(self) -> torch.dtype:
        return getattr(torch, self.compute_dtype)

    def to_dict(self) -> dict:
        return asdict(self)


def config_for_depth(
    depth: int,
    aspect_ratio: int = 64,
    head_dim: int = 128,
    sequence_len: int = 2048,
    vocab_size: int = 32768,
    window_pattern: str = "SSSL",
    head_gate: bool = False,
    compute_dtype: str = "bfloat16",
) -> GPTConfig:
    """The depth dial: one number sets width and heads (nanochat's ``build_model_meta``)."""
    model_dim = math.ceil(depth * aspect_ratio / head_dim) * head_dim
    n_head = model_dim // head_dim
    return GPTConfig(
        sequence_len=sequence_len,
        vocab_size=vocab_size,
        n_layer=depth,
        n_head=n_head,
        n_kv_head=n_head,
        n_embd=model_dim,
        window_pattern=window_pattern,
        head_gate=head_gate,
        compute_dtype=compute_dtype,
    )


def norm(x: torch.Tensor) -> torch.Tensor:
    """RMSNorm with no learned scale."""
    return F.rms_norm(x, (x.size(-1),))


class Linear(nn.Linear):
    """A bias-free linear layer whose float32 weights are cast to the activations' dtype.

    The optimizer keeps float32 master weights; the matmul runs in bfloat16.
    Every matmul in the model goes through this class, which is how
    ``num_matmul_params`` counts them.
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__(in_features, out_features, bias=False)

    def forward(self, x):
        return F.linear(x, self.weight.to(dtype=x.dtype))


def has_value_embedding(layer_idx: int, n_layer: int) -> bool:
    """Value embeddings on alternate layers, always including the last."""
    return layer_idx % 2 == (n_layer - 1) % 2


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate pairs of channels by a position-dependent angle (RoPE).

    x is (B, T, H, D). Channel i is paired with channel i + D/2. The rotation is
    by -theta, nanochat's convention; only the relative angle between a query and
    a key matters, so the sign doesn't change what the model can learn.
    """
    d = x.shape[3] // 2
    x1, x2 = x[..., :d], x[..., d:]
    return torch.cat([x1 * cos + x2 * sin, x1 * (-sin) + x2 * cos], dim=3)


class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPTConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_head, self.n_kv_head, self.head_dim = config.n_head, config.n_kv_head, config.head_dim
        if config.n_embd % config.n_head or config.n_head % config.n_kv_head:
            raise ValueError("n_embd must divide into n_head heads, and n_head into n_kv_head groups")
        self.c_q = Linear(config.n_embd, config.n_head * self.head_dim)
        self.c_k = Linear(config.n_embd, config.n_kv_head * self.head_dim)
        self.c_v = Linear(config.n_embd, config.n_kv_head * self.head_dim)
        self.c_proj = Linear(config.n_embd, config.n_embd)
        self.ve_gate = Linear(VE_GATE_CHANNELS, config.n_kv_head) if has_value_embedding(layer_idx, config.n_layer) else None
        self.head_gate = Linear(config.n_embd, config.n_head) if config.head_gate else None

    def forward(self, x, ve, cos_sin, window: int, backend: str, kv_cache=None):
        B, T, _ = x.shape
        q = self.c_q(x).view(B, T, self.n_head, self.head_dim)
        k = self.c_k(x).view(B, T, self.n_kv_head, self.head_dim)
        v = self.c_v(x).view(B, T, self.n_kv_head, self.head_dim)

        # Value residual: add a learned per-token embedding to the values, scaled by
        # a gate in (0, 3) per KV head that depends on the current token.
        if ve is not None:
            gate = 3 * torch.sigmoid(self.ve_gate(x[..., :VE_GATE_CHANNELS]))  # (B, T, n_kv_head)
            v = v + gate.unsqueeze(-1) * ve.view(B, T, self.n_kv_head, self.head_dim)

        cos, sin = cos_sin
        q, k = apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)
        q, k = norm(q) * QK_SCALE, norm(k) * QK_SCALE

        if kv_cache is None:
            y = causal_attention(q, k, v, window=window, backend=backend)  # (B, T, n_head, head_dim)
        else:  # generating: attend over the cache too, and add these keys and values to it
            y = cached_attention(q, k, v, kv_cache, self.layer_idx, window, backend)
            if self.layer_idx == kv_cache.n_layers - 1:
                kv_cache.advance(T)

        # Optional per-head output gate: each head's output scaled by 2*sigmoid(w . x),
        # which is exactly 1 at initialisation (zero weights), so a gated model starts
        # out computing the same function as an ungated one.
        if self.head_gate is not None:
            y = y * (2 * torch.sigmoid(self.head_gate(x))).unsqueeze(-1)

        return self.c_proj(y.reshape(B, T, -1))


class MLP(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.c_fc = Linear(config.n_embd, 4 * config.n_embd)
        self.c_proj = Linear(4 * config.n_embd, config.n_embd)

    def forward(self, x):
        return self.c_proj(F.relu(self.c_fc(x)).square())


class Block(nn.Module):
    def __init__(self, config: GPTConfig, layer_idx: int):
        super().__init__()
        self.attn = CausalSelfAttention(config, layer_idx)
        self.mlp = MLP(config)

    def forward(self, x, ve, cos_sin, window, backend, kv_cache=None):
        x = x + self.attn(norm(x), ve, cos_sin, window, backend, kv_cache)
        return x + self.mlp(norm(x))


class GPT(nn.Module):
    """The model. Build it, then call ``init_weights()``; see ``build_model``.

    ``__init__`` only creates parameters (no values), so the model can be built on
    the ``meta`` device to count parameters without allocating memory.
    """

    def __init__(self, config: GPTConfig, attention_backend: str = "sdpa"):
        super().__init__()
        self.config = config
        self.attention_backend = attention_backend
        self.windows = window_sizes(config)
        V, d = config.vocab_size, config.n_embd
        kv_dim = config.n_kv_head * config.head_dim
        self.wte = nn.Embedding(V, d)
        self.blocks = nn.ModuleList([Block(config, i) for i in range(config.n_layer)])
        self.lm_head = Linear(d, V)
        self.value_embeds = nn.ModuleDict(
            {str(i): nn.Embedding(V, kv_dim) for i in range(config.n_layer) if has_value_embedding(i, config.n_layer)}
        )
        # Learned scalars (values set in init_weights).
        self.resid_lambdas = nn.Parameter(torch.empty(config.n_layer))
        self.x0_lambdas = nn.Parameter(torch.empty(config.n_layer))
        self.smear_gate = Linear(SMEAR_GATE_CHANNELS, 1)
        self.smear_lambda = nn.Parameter(torch.empty(1))
        self.backout_lambda = nn.Parameter(torch.empty(1))
        # RoPE tables, recomputed in init_weights and not saved in checkpoints.
        self.rotary_len = config.sequence_len * 10
        self.register_buffer("cos", torch.empty(1, self.rotary_len, 1, config.head_dim // 2), persistent=False)
        self.register_buffer("sin", torch.empty(1, self.rotary_len, 1, config.head_dim // 2), persistent=False)

    # --- initialisation ---------------------------------------------------------------------------

    @torch.no_grad()
    def init_weights(self, seed: int | None = None) -> None:
        """nanochat's initialisation, in one place.

        Embeddings normal(0, 0.8); output head normal(0, 0.001), so the first
        predictions are almost uniform and the first loss is close to ln(vocab).
        q, k, v and value embeddings uniform with std 1/sqrt(width); the MLP's
        input 0.4 times that; both output projections zero, so every block starts
        as the identity. Gates start slightly open; the head gate starts at exactly 1.
        """
        if seed is not None:
            torch.manual_seed(seed)
        cfg = self.config
        s = math.sqrt(3) / math.sqrt(cfg.n_embd)  # uniform(-s, s) has std 1/sqrt(n_embd)
        nn.init.normal_(self.wte.weight, std=0.8)
        nn.init.normal_(self.lm_head.weight, std=0.001)
        for block in self.blocks:
            a = block.attn
            for lin in (a.c_q, a.c_k, a.c_v):
                nn.init.uniform_(lin.weight, -s, s)
            nn.init.zeros_(a.c_proj.weight)
            nn.init.uniform_(block.mlp.c_fc.weight, -0.4 * s, 0.4 * s)
            nn.init.zeros_(block.mlp.c_proj.weight)
            if a.ve_gate is not None:
                nn.init.uniform_(a.ve_gate.weight, 0.0, 0.02)
            if a.head_gate is not None:
                nn.init.zeros_(a.head_gate.weight)
        for ve in self.value_embeds.values():
            nn.init.uniform_(ve.weight, -s, s)
        n = cfg.n_layer
        frac = torch.arange(n, dtype=torch.float32) / max(n - 1, 1)
        self.resid_lambdas.copy_(1.15 - 0.10 * frac)  # stronger residual early, weaker deep
        self.x0_lambdas.copy_(0.20 - 0.15 * frac)  # more of the input embedding early
        nn.init.uniform_(self.smear_gate.weight, 0.0, 0.02)
        nn.init.zeros_(self.smear_lambda)
        nn.init.constant_(self.backout_lambda, 0.2)
        cos, sin = rotary_tables(self.rotary_len, cfg.head_dim, device=self.wte.weight.device)
        self.cos.copy_(cos)
        self.sin.copy_(sin)
        # Embedding tables are stored in the compute dtype to save memory (nanochat
        # does the same); the optimizer handles bfloat16 embeddings well.
        if cfg.dtype != torch.float16:
            self.wte.to(dtype=cfg.dtype)
            for ve in self.value_embeds.values():
                ve.to(dtype=cfg.dtype)

    # --- forward ---------------------------------------------------------------------------------

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None, loss_reduction: str = "mean",
                kv_cache=None):
        """Logits for every position, or the cross-entropy loss if ``targets`` is given.

        ``targets`` equal to -1 are ignored (the SFT loss uses this for non-assistant tokens).
        With ``kv_cache`` (track3/attention.py), ``idx`` continues the cached tokens: the
        engine (track3/engine.py) feeds the prompt once, then one token at a time.
        """
        cfg = self.config
        B, T = idx.shape
        T0 = 0 if kv_cache is None else kv_cache.get_pos()
        if T0 + T > self.rotary_len:
            raise ValueError(f"sequence of {T0 + T} tokens exceeds the RoPE table ({self.rotary_len})")
        dtype = cfg.dtype
        cos_sin = self.cos[:, T0 : T0 + T].to(dtype), self.sin[:, T0 : T0 + T].to(dtype)

        x = norm(self.wte(idx).to(dtype))
        # Smear: add a gated share of the previous token's embedding (cheap bigram information).
        # With a cache, the previous token of the first new position is the cache's last one.
        prev = None
        if kv_cache is not None:
            prev, kv_cache.prev_embedding = kv_cache.prev_embedding, x[:, -1:, :]
        first = x[:, :1]
        if prev is not None:  # nanochat skips this when a prompt arrives in several chunks; we don't
            first = first + self.smear_lambda.to(dtype) * torch.sigmoid(self.smear_gate(first[..., :SMEAR_GATE_CHANNELS])) * prev
        if T > 1:
            gate = self.smear_lambda.to(dtype) * torch.sigmoid(self.smear_gate(x[:, 1:, :SMEAR_GATE_CHANNELS]))
            x = torch.cat([first, x[:, 1:] + gate * x[:, :-1]], dim=1)
        else:
            x = first

        x0 = x
        backout_layer = cfg.n_layer // 2
        x_backout = None
        for i, block in enumerate(self.blocks):
            x = self.resid_lambdas[i].to(dtype) * x + self.x0_lambdas[i].to(dtype) * x0
            ve = self.value_embeds[str(i)](idx).to(dtype) if str(i) in self.value_embeds else None
            x = block(x, ve, cos_sin, self.windows[i], self.attention_backend, kv_cache)
            if i == backout_layer:
                x_backout = x
        x = norm(x - self.backout_lambda.to(dtype) * x_backout)

        logits = self.lm_head(x).float()
        logits = LOGIT_SOFTCAP * torch.tanh(logits / LOGIT_SOFTCAP)
        if targets is None:
            return logits
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-1, reduction=loss_reduction)

    def get_device(self):
        """Where the weights are (nanochat's name, so its engine and evaluation code can drive this model)."""
        return self.wte.weight.device

    @torch.inference_mode()
    def generate(self, tokens: list[int], max_tokens: int, temperature: float = 1.0, top_k: int | None = None, seed: int = 42):
        """Sample one token at a time (no KV cache: simple, slow, fine for short samples)."""
        device = self.wte.weight.device
        rng = torch.Generator(device=device).manual_seed(seed) if temperature > 0 else None
        ids = torch.tensor([tokens], dtype=torch.long, device=device)
        for _ in range(max_tokens):
            logits = self.forward(ids[:, -self.config.sequence_len :])[:, -1, :]
            if top_k:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            if temperature > 0:
                nxt = torch.multinomial(F.softmax(logits / temperature, dim=-1), 1, generator=rng)
            else:
                nxt = logits.argmax(dim=-1, keepdim=True)
            ids = torch.cat([ids, nxt], dim=1)
            yield int(nxt.item())

    # --- counting ---------------------------------------------------------------------------------

    def num_matmul_params(self) -> int:
        """Parameters used in matmuls with the token stream: 2 FLOPs each per token, forward."""
        return sum(m.weight.numel() for m in self.modules() if isinstance(m, Linear))

    def param_counts(self) -> dict:
        """Parameters by group, as nanochat reports them for its scaling analysis."""
        counts = {
            "wte": self.wte.weight.numel(),
            "value_embeds": sum(p.numel() for p in self.value_embeds.parameters()),
            "lm_head": self.lm_head.weight.numel(),
            "transformer_matrices": sum(p.numel() for p in self.blocks.parameters()),
            "scalars": sum(p.numel() for p in (self.resid_lambdas, self.x0_lambdas, self.smear_gate.weight,
                                               self.smear_lambda, self.backout_lambda)),
        }
        counts["total"] = sum(counts.values())
        if counts["total"] != sum(p.numel() for p in self.parameters()):
            raise AssertionError("parameter groups don't cover every parameter")
        # nanochat sizes its training horizon by these: the block matrices plus the output head.
        counts["scaling"] = counts["transformer_matrices"] + counts["lm_head"]
        return counts

    def flops_per_token(self) -> int:
        """Training FLOPs per token (forward + backward), nanochat's estimate.

        6 per matmul parameter, plus 12 * heads * head_dim * attended length per
        layer for the attention scores; a sliding window shortens the attended length.
        """
        cfg = self.config
        attn = sum(12 * cfg.n_head * cfg.head_dim * min(w, cfg.sequence_len) for w in self.windows)
        return 6 * self.num_matmul_params() + attn


def window_sizes(config: GPTConfig) -> list[int]:
    """How far back each layer can attend. The last layer always sees the full context."""
    pattern = config.window_pattern.upper()
    if not pattern or set(pattern) - {"S", "L"}:
        raise ValueError(f"window_pattern must use only S and L, got {config.window_pattern!r}")
    long = config.sequence_len
    short = math.ceil(long / 4 / 128) * 128  # a quarter, rounded up to a 128-token tile (2048 -> 512)
    sizes = [long if pattern[i % len(pattern)] == "L" else short for i in range(config.n_layer)]
    sizes[-1] = long
    return sizes


def rotary_tables(seq_len: int, head_dim: int, base: float = ROPE_BASE, device=None):
    """cos and sin of position * frequency, shaped (1, seq_len, 1, head_dim/2), in float32."""
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    freqs = torch.outer(torch.arange(seq_len, dtype=torch.float32, device=device), inv_freq)
    return freqs.cos()[None, :, None, :], freqs.sin()[None, :, None, :]


def build_model(config: GPTConfig, device="cpu", seed: int | None = 0, attention_backend: str = "sdpa") -> GPT:
    """Create the parameters on the meta device, allocate them on ``device``, then initialise."""
    if attention_backend == "fa3":
        from track3.attention import load_fa3

        load_fa3()  # before any torch.compile traces the model (track3/attention.py, load_fa3)
    with torch.device("meta"):
        model = GPT(config, attention_backend)
    model.to_empty(device=device)
    model.init_weights(seed)
    return model


def count_params(config: GPTConfig) -> dict:
    """Parameter counts without allocating any memory."""
    with torch.device("meta"):
        return GPT(config).param_counts()
