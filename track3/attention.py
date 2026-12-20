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

import functools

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


@functools.cache
def _fa3():
    """FlashAttention-3's interface, from the kernel nanochat uses on Hopper GPUs."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        raise RuntimeError("the fa3 backend needs a Hopper GPU (H100 or H200); use backend='sdpa'")
    from kernels import get_kernel  # installed in the Modal GPU image only

    return get_kernel("varunneal/flash-attention-3").flash_attn_interface
