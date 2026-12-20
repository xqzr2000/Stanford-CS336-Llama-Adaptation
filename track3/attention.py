"""Causal attention with an optional sliding window, behind one function.

``window`` follows FlashAttention's convention, as nanochat does: query i may
attend to key j when j <= i and i - j <= window, so it sees window + 1 positions,
itself included. A window at least as long as the sequence means full causal
attention.

Two backends compute the same thing:

* ``sdpa``: PyTorch's ``scaled_dot_product_attention``. It runs anywhere, and is
  the reference that the tests check. With a short window it needs an explicit
  mask, which is slow on GPUs.
* ``fa3``: FlashAttention-3 on Hopper GPUs (H100), loaded at run time from the
  Hugging Face kernel hub, as nanochat does. It handles windows natively and is
  much faster. It can't run on a CPU or a T4, so the pilot (Phase 3) checks it
  against ``sdpa`` on an H100 before any long run.
"""

from __future__ import annotations


import torch
import torch.nn.functional as F

BACKENDS = ("sdpa", "fa3")


def causal_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, window: int, backend: str = "sdpa") -> torch.Tensor:
    """q is (B, T, H, D); k and v are (B, T, H_kv, D) with H a multiple of H_kv. Returns (B, T, H, D)."""
    if backend == "sdpa":
        return _sdpa(q, k, v, window)
    if backend == "fa3":
        return _fa3().flash_attn_func(q, k, v, causal=True, window_size=(window, 0))
    raise ValueError(f"unknown attention backend {backend!r}; choose from {BACKENDS}")


def window_mask(T: int, window: int, device=None) -> torch.Tensor:
    """(T, T) boolean mask: True where query i may attend to key j."""
    i = torch.arange(T, device=device).unsqueeze(1)
    j = torch.arange(T, device=device).unsqueeze(0)
    return (j <= i) & (i - j <= window)


def _sdpa(q, k, v, window):
    T = q.size(1)
    q, k, v = (t.transpose(1, 2) for t in (q, k, v))  # (B, H, T, D)
    gqa = q.size(1) != k.size(1)
    if window >= T - 1:
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=gqa)
    else:
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=window_mask(T, window, q.device), enable_gqa=gqa)
    return y.transpose(1, 2)


# The kernel nanochat loads, pinned to the revision current on December 19, 2026 (last changed March 20, 2026).
# It has a build for our PyTorch 2.8 with CUDA 12.8 (build/torch28-cxx11-cu128-x86_64-linux).
FA3_REPO = "varunneal/flash-attention-3"
FA3_REVISION = "de87b9b5af06dd9984df595bef90b2eba44b181a"


_FA3 = None  # the loaded interface; set once, outside any compiled code (load_fa3)


def load_fa3():
    """Load FlashAttention-3 now, eagerly. ``build_model`` calls this for the fa3 backend.

    It must happen before ``torch.compile`` traces the model: otherwise the compiler traces
    into the kernel hub's download code, which it can't (the third smoke run, December 20).
    Like nanochat, which loads its kernel when its module is imported.
    """
    global _FA3
    if _FA3 is None:
        _FA3 = _fetch_fa3()
    return _FA3


def _fa3():
    """The loaded interface; inside compiled code this is a plain global read."""
    return _FA3 if _FA3 is not None else load_fa3()


def _fetch_fa3():
    """FlashAttention-3's interface, from the kernel nanochat uses on Hopper GPUs."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        raise RuntimeError("the fa3 backend needs a Hopper GPU (H100 or H200); use backend='sdpa'")
    from kernels import get_kernel  # installed in the Modal GPU image only

    # With the kernels version the Modal image pins (0.12.3, of the same date as this revision; see
    # track3/modal_train.py). Newer kernels look for a new "kernel" repository type on the Hub,
    # which this repository isn't, and add a publisher-trust check it fails.
    return get_kernel(FA3_REPO, revision=FA3_REVISION).flash_attn_interface


def check_backends(device="cuda", dtype=torch.bfloat16, T: int = 1024, windows=(1024, 255, 64), seed: int = 0) -> dict:
    """Largest difference between the fa3 and sdpa backends, on random inputs, per window.

    The pilot runs this first: FlashAttention-3 must compute the same attention,
    with the same window convention, as the reference before any long run uses it.
    bfloat16 differences of a few thousandths are normal (different summation order).
    """
    g = torch.Generator(device=device).manual_seed(seed)
    q = torch.randn(2, T, 8, 128, device=device, dtype=dtype, generator=g)
    k = torch.randn(2, T, 8, 128, device=device, dtype=dtype, generator=g)
    v = torch.randn(2, T, 8, 128, device=device, dtype=dtype, generator=g)
    out = {}
    for w in windows:
        a = causal_attention(q, k, v, w, backend="sdpa").float()
        b = causal_attention(q, k, v, w, backend="fa3").float()
        out[w] = (a - b).abs().max().item()
    return out


# --- inference with a KV cache ----------------------------------------------------------------

class KVCache:
    """Keys and values of the tokens seen so far, for generating one token at a time.

    nanochat's ``KVCache`` (``nanochat/engine.py``): tensors in FlashAttention's
    (B, T, H, D) layout, one position counter for the whole batch, and the previous
    token's embedding for the smear (``prev_embedding``), set by the model.
    """

    def __init__(self, batch_size, num_heads, seq_len, head_dim, num_layers, device, dtype):
        self.batch_size, self.max_seq_len, self.n_layers = batch_size, seq_len, num_layers
        self.n_heads, self.head_dim = num_heads, head_dim
        self.k_cache = torch.zeros(num_layers, batch_size, seq_len, num_heads, head_dim, device=device, dtype=dtype)
        self.v_cache = torch.zeros(num_layers, batch_size, seq_len, num_heads, head_dim, device=device, dtype=dtype)
        self.cache_seqlens = torch.zeros(batch_size, dtype=torch.int32, device=device)
        self.prev_embedding = None

    def reset(self):
        self.cache_seqlens.zero_()
        self.prev_embedding = None

    def get_pos(self) -> int:
        return int(self.cache_seqlens[0].item())

    def get_layer_cache(self, layer_idx):
        return self.k_cache[layer_idx], self.v_cache[layer_idx]

    def advance(self, num_tokens):
        self.cache_seqlens += num_tokens

    def prefill(self, other: "KVCache"):
        """Copy a batch-1 cache into every row of this one (one prompt, several samples)."""
        assert self.get_pos() == 0, "Cannot prefill a non-empty KV cache"
        assert self.n_layers == other.n_layers and self.n_heads == other.n_heads and self.head_dim == other.head_dim
        assert self.max_seq_len >= other.max_seq_len
        pos = other.get_pos()
        self.k_cache[:, :, :pos] = other.k_cache[:, :, :pos]
        self.v_cache[:, :, :pos] = other.v_cache[:, :, :pos]
        self.cache_seqlens.fill_(pos)
        if other.prev_embedding is not None:
            self.prev_embedding = other.prev_embedding.expand(self.batch_size, -1, -1).clone()


def _sdpa_cached(q, k, v, window):
    """q is (B, H, Tq, D), k and v (B, H, Tk, D), the queries being the last Tq positions."""
    Tq, Tk = q.size(2), k.size(2)
    gqa = q.size(1) != k.size(1)
    if window >= Tq and Tq == Tk:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=gqa)
    if Tq == 1:
        if window < Tk:
            start = max(0, Tk - (window + 1))
            k, v = k[:, :, start:], v[:, :, start:]
        return F.scaled_dot_product_attention(q, k, v, is_causal=False, enable_gqa=gqa)
    row = (Tk - Tq) + torch.arange(Tq, device=q.device).unsqueeze(1)
    col = torch.arange(Tk, device=q.device).unsqueeze(0)
    mask = (col <= row) & ((row - col) <= window)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=gqa)


def cached_attention(q, k, v, cache: KVCache, layer_idx: int, window: int, backend: str = "sdpa") -> torch.Tensor:
    """Attention for new tokens over the cache plus themselves; writes k and v into the cache.

    q is (B, T_new, H, D), k and v (B, T_new, H_kv, D). The same window convention as
    ``causal_attention``. nanochat's ``flash_attn_with_kvcache`` and its SDPA fallback.
    """
    k_cache, v_cache = cache.get_layer_cache(layer_idx)
    if backend == "fa3":
        return _fa3().flash_attn_with_kvcache(q, k_cache, v_cache, k=k, v=v, cache_seqlens=cache.cache_seqlens,
                                             causal=True, window_size=(window, 0))
    if backend != "sdpa":
        raise ValueError(f"unknown attention backend {backend!r}; choose from {BACKENDS}")
    T_new, pos = q.size(1), cache.get_pos()
    k_cache[:, pos : pos + T_new] = k
    v_cache[:, pos : pos + T_new] = v
    y = _sdpa_cached(q.transpose(1, 2), k_cache[:, : pos + T_new].transpose(1, 2),
                     v_cache[:, : pos + T_new].transpose(1, 2), window)
    return y.transpose(1, 2)
