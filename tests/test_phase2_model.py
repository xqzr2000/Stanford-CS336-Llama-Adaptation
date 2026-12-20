"""Phase 2 tests for the model (track3/model.py) and attention (track3/attention.py).

Small configurations on CPU in float32, so results are exact enough to compare.
One test checks the model against nanochat itself; it runs only when
TRACK3_NANOCHAT points to a clone of nanochat at commit 92d63d4.
"""

from __future__ import annotations

import math
import os
import sys

import pytest

torch = pytest.importorskip("torch")  # Codespaces: uv run --locked --extra cpu pytest

from track3.attention import causal_attention, window_mask
from track3.model import GPT, GPTConfig, build_model, config_for_depth, count_params

V = 512


def small_config(**overrides) -> GPTConfig:
    base = dict(sequence_len=64, vocab_size=V, n_layer=5, n_head=4, n_kv_head=2, n_embd=64,
                window_pattern="SSL", compute_dtype="float32")
    return GPTConfig(**{**base, **overrides})


def perturbed(model: GPT, scale=0.02, seed=1) -> GPT:
    """Nudge every weight, so the zero-initialised projections are active too."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.add_((scale * torch.randn(p.shape, generator=g)).to(p.dtype))
    return model


# --- the depth dial and the parameter counts ---------------------------------------------------


def test_depth_dial():
    c24, c26 = config_for_depth(24), config_for_depth(26)
    assert (c24.n_embd, c24.n_head, c24.head_dim) == (1536, 12, 128)
    assert (c26.n_embd, c26.n_head) == (1664, 13)
    assert c24.n_kv_head == c24.n_head


def test_counts_match_nanochat():
    """Numbers from nanochat 92d63d4's own model at the same configurations."""
    c12, c24 = count_params(config_for_depth(12)), count_params(config_for_depth(24))
    assert c12["total"] == 286_261_730
    assert c24["total"] == 1_384_122_122
    assert c24["scaling"] == 729_810_624
    with torch.device("meta"):
        m = GPT(config_for_depth(24))
    assert m.flops_per_token() == 4_775_225_616
    assert m.windows == [512, 512, 512, 2048] * 5 + [512, 512, 512, 2048]


def test_head_gate_parameters():
    off, on = count_params(config_for_depth(24)), count_params(config_for_depth(24, head_gate=True))
    assert on["total"] - off["total"] == 24 * 1536 * 12
    assert (on["total"] - off["total"]) / off["total"] < 0.0004


# --- attention ------------------------------------------------------------------------------------


def reference_attention(q, k, v, window):
    """Attention written out longhand: scores, mask, softmax, weighted sum."""
    B, T, H, D = q.shape
    k = k.repeat_interleave(H // k.size(2), dim=2)
    v = v.repeat_interleave(H // v.size(2), dim=2)
    scores = torch.einsum("bihd,bjhd->bhij", q, k) / math.sqrt(D)
    scores = scores.masked_fill(~window_mask(T, window), float("-inf"))
    return torch.einsum("bhij,bjhd->bihd", scores.softmax(-1), v)


@pytest.mark.parametrize("window", [0, 1, 5, 15, 16, 100])
@pytest.mark.parametrize("kv_heads", [4, 2, 1])
def test_attention_matches_reference(window, kv_heads):
    torch.manual_seed(0)
    q = torch.randn(2, 16, 4, 8)
    k, v = torch.randn(2, 16, kv_heads, 8), torch.randn(2, 16, kv_heads, 8)
    torch.testing.assert_close(causal_attention(q, k, v, window), reference_attention(q, k, v, window))


def test_sliding_window_limits_reach():
    torch.manual_seed(0)
    q, k, v = torch.randn(1, 20, 2, 8), torch.randn(1, 20, 2, 8), torch.randn(1, 20, 2, 8)
    y = causal_attention(q, k, v, window=4)
    k2, v2 = k.clone(), v.clone()
    k2[:, 10], v2[:, 10] = 5.0, 5.0  # change position 10
    y2 = causal_attention(q, k2, v2, window=4)
    changed = (y - y2).abs().amax(dim=(0, 2, 3)) > 0
    assert changed.nonzero().flatten().tolist() == [10, 11, 12, 13, 14]  # only positions 10..10+window


def test_unknown_backend_and_fa3_without_hopper():
    x = torch.randn(1, 4, 1, 8)
    with pytest.raises(ValueError):
        causal_attention(x, x, x, 3, backend="flash9")
    if not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9):
        with pytest.raises(RuntimeError, match="Hopper"):
            causal_attention(x, x, x, 3, backend="fa3")


# --- the model ------------------------------------------------------------------------------------


@pytest.mark.parametrize("overrides", [{}, {"head_gate": True}, {"window_pattern": "L"}, {"n_kv_head": 4}])
def test_causality(overrides):
    """Changing later tokens must not change the predictions at earlier positions."""
    model = perturbed(build_model(small_config(**overrides)))
    torch.manual_seed(0)
    idx = torch.randint(0, V, (2, 64))
    t = 40
    idx2 = idx.clone()
    idx2[:, t:] = torch.randint(0, V, (2, 64 - t))
    with torch.no_grad():
        a, b = model(idx), model(idx2)
    assert torch.equal(a[:, :t], b[:, :t])
    assert not torch.equal(a[:, t:], b[:, t:])


def test_loss_at_initialisation_is_log_vocab():
    model = build_model(small_config())
    idx = torch.randint(0, V, (4, 64))
    assert abs(model(idx, idx).item() - math.log(V)) < 0.02


def test_head_gate_starts_as_identity():
    """With the gate's weights at zero, the gated model computes the same function."""
    a, b = build_model(small_config(), seed=3), build_model(small_config(head_gate=True), seed=3)
    b_params = dict(b.named_parameters())
    for name, p in a.named_parameters():  # every shared weight is initialised identically
        assert torch.equal(p, b_params[name])
    assert all(torch.equal(blk.attn.head_gate.weight, torch.zeros_like(blk.attn.head_gate.weight)) for blk in b.blocks)
    perturbed(a, seed=5)  # make every path active, then give b the same shared weights
    missing, unexpected = b.load_state_dict(a.state_dict(), strict=False)
    assert all("head_gate" in k for k in missing) and not unexpected
    idx = torch.randint(0, V, (2, 64))
    with torch.no_grad():
        assert torch.equal(a(idx), b(idx))


def test_ignored_targets():
    model = perturbed(build_model(small_config()))
    idx = torch.randint(0, V, (2, 64))
    targets = idx.clone()
    targets[:, :32] = -1
    full = model(idx, idx, loss_reduction="none").view(2, 64)
    assert torch.allclose(model(idx, targets), full[:, 32:].mean())


def test_tiny_model_learns():
    """A few AdamW steps on one batch must drive the loss well down: gradients reach every part."""
    torch.manual_seed(0)
    model = build_model(small_config())
    idx = torch.randint(0, V, (4, 64))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    first = None
    for _ in range(60):
        loss = model(idx[:, :-1], idx[:, 1:])
        first = first or loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.5 * first
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_bfloat16_matches_float32_roughly():
    torch.manual_seed(0)
    idx = torch.randint(0, V, (2, 64))
    f32 = perturbed(build_model(small_config(), seed=0))
    bf16 = perturbed(build_model(small_config(compute_dtype="bfloat16"), seed=0))
    l32, l16 = f32(idx, idx).item(), bf16(idx, idx).item()
    assert math.isfinite(l16) and abs(l32 - l16) < 0.05


def test_generate_is_deterministic():
    model = perturbed(build_model(small_config()))
    a = list(model.generate([1, 2, 3], 10, temperature=0))
    b = list(model.generate([1, 2, 3], 10, temperature=0))
    c = list(model.generate([1, 2, 3], 10, temperature=1.0, seed=7))
    assert a == b and len(c) == 10 and all(0 <= t < V for t in c)


@pytest.mark.skipif(not os.environ.get("TRACK3_NANOCHAT"), reason="set TRACK3_NANOCHAT to a nanochat clone at 92d63d4")
def test_same_outputs_as_nanochat():
    """Load nanochat's weights into our model: the outputs must be identical."""
    sys.path.insert(0, os.environ["TRACK3_NANOCHAT"])
    from nanochat.gpt import GPT as NanoGPT, GPTConfig as NanoConfig

    cfg = small_config()
    torch.manual_seed(0)
    ref = NanoGPT(NanoConfig(sequence_len=64, vocab_size=V, n_layer=5, n_head=4, n_kv_head=2, n_embd=64,
                             window_pattern="SSL"), pad_vocab_size_to=1)
    ref.init_weights()
    perturbed(ref)
    ours = build_model(cfg)
    renamed = {k.replace("transformer.wte", "wte").replace("transformer.h.", "blocks."): v for k, v in ref.state_dict().items()}
    ours.load_state_dict(renamed, strict=True)
    idx = torch.randint(0, V, (2, 64))
    with torch.no_grad():
        assert torch.equal(ref(idx), ours(idx))


def test_fa3_is_loaded_once_eagerly_and_never_traced(monkeypatch):
    """FA3 comes from nanochat's kernel repository at a fixed commit, is loaded when the model is
    built, and torch.compile only sees a global read, never the kernel hub's download code."""
    import sys
    import types

    from track3 import attention

    calls = []

    def flash_attn_func(q, k, v, causal, window_size):  # stands in for the kernel: the reference attention
        return attention._sdpa(q, k, v, window_size[0])

    fake = types.ModuleType("kernels")
    fake.get_kernel = lambda repo, **kw: calls.append((repo, kw)) or types.SimpleNamespace(
        flash_attn_interface=types.SimpleNamespace(flash_attn_func=flash_attn_func))
    monkeypatch.setitem(sys.modules, "kernels", fake)
    monkeypatch.setattr(attention, "_FA3", None)
    with monkeypatch.context() as gpu:  # pretend to be on an H100 only while the kernel is loaded
        gpu.setattr(torch.cuda, "is_available", lambda: True)
        gpu.setattr(torch.cuda, "get_device_capability", lambda *a: (9, 0))
        model = build_model(config_for_depth(2, head_dim=64, sequence_len=64, compute_dtype="float32"), seed=0,
                            attention_backend="fa3")
    assert calls == [(attention.FA3_REPO, {"revision": attention.FA3_REVISION})]  # loaded by build_model
    x = torch.randint(0, 1000, (2, 64))
    torch._dynamo.reset()
    compiled = torch.compile(model, backend="eager", fullgraph=True)  # fails if tracing reaches get_kernel
    with torch.no_grad():
        assert torch.allclose(compiled(x), model(x))
    assert len(calls) == 1  # never fetched again


def test_modal_image_pins_the_kernels_version_that_loads_fa3():
    from pathlib import Path

    src = (Path(__file__).parents[1] / "track3" / "modal_train.py").read_text()
    assert '"kernels==0.12.3"' in src  # newer kernels can't load varunneal/flash-attention-3 (Dec 20 smoke runs)
