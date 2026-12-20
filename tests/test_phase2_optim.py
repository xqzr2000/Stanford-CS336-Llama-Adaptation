"""Phase 2 tests for the optimizer (track3/optim.py) and schedules (track3/schedule.py).

One test steps nanochat's optimizer and ours side by side; it runs only when
TRACK3_NANOCHAT points to a clone of nanochat at commit 92d63d4.
"""

from __future__ import annotations

import copy
import math
import os
import sys

import pytest

torch = pytest.importorskip("torch")  # Codespaces: uv run --locked --extra cpu pytest

from track3.model import GPTConfig, build_model
from track3.optim import MuonAdamW, adamw_update, build_optimizer, muon_update, orthogonalize, param_groups
from track3.schedule import apply_schedule, lr_multiplier, muon_momentum, muon_weight_decay, training_plan

V = 512


def small_model(seed=0):
    cfg = GPTConfig(sequence_len=64, vocab_size=V, n_layer=4, n_head=4, n_kv_head=2, n_embd=64,
                    window_pattern="SSL", compute_dtype="float32")
    return build_model(cfg, seed=seed)


def t(x):
    return torch.tensor(float(x))


# --- the update rules ----------------------------------------------------------------------------


def test_adamw_matches_torch():
    torch.manual_seed(0)
    p = torch.randn(10, 7)
    ref = torch.nn.Parameter(p.clone())
    opt = torch.optim.AdamW([ref], lr=1e-2, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.1)
    m, v = torch.zeros_like(p), torch.zeros_like(p)
    for step in range(1, 6):
        g = torch.randn(10, 7)
        ref.grad = g.clone()
        opt.step()
        adamw_update(p, g, m, v, t(step), t(1e-2), t(0.8), t(0.95), t(1e-10), t(0.1))
    torch.testing.assert_close(p, ref.detach(), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("shape", [(64, 32), (32, 64), (48, 48)])
def test_orthogonalize_evens_out_singular_values(shape):
    torch.manual_seed(0)
    k = min(shape)
    U, _ = torch.linalg.qr(torch.randn(shape[0], k))
    W, _ = torch.linalg.qr(torch.randn(shape[1], k))
    G = U @ torch.diag(torch.logspace(0, -2, k)) @ W.T  # singular values from 1 down to 0.01
    s = torch.linalg.svdvals(orthogonalize(G))
    assert s.max() < 1.2 and s.min() > 0.3  # was a 100x spread; now within a factor of 4


def test_muon_step_size_and_direction():
    """First step from empty buffers: the update has norm lr * sqrt(min(m, n)), along the gradient's polar factor."""
    torch.manual_seed(0)
    g = torch.randn(1, 40, 24)
    p = torch.randn(1, 40, 24)
    p0 = p.clone()
    mb, smb = torch.zeros_like(g), torch.zeros(1, 40, 1)
    muon_update(g.clone(), p, mb, smb, t(0.95), t(0.01), t(0.0), t(0.9), 5, -1, None)
    delta = p0 - p
    assert abs(delta.norm().item() - 0.01 * math.sqrt(24)) < 1e-4
    cos = torch.nn.functional.cosine_similarity(delta.flatten(), g.flatten(), dim=0)
    assert cos > 0.5  # same general direction as the gradient, not the same matrix


def test_cautious_weight_decay_only_where_signs_agree():
    torch.manual_seed(0)
    g, p = torch.randn(1, 16, 16), torch.randn(1, 16, 16)
    out = {}
    for wd in (0.0, 0.5):
        q = p.clone()
        muon_update(g.clone(), q, torch.zeros_like(g), torch.zeros(1, 16, 1), t(0.95), t(0.1), t(wd), t(0.9), 5, -1, None)
        out[wd] = q
    decayed = out[0.0] != out[0.5]
    upd = p - out[0.0]  # the update direction (without decay), sign of lr * g
    assert decayed.any() and (~decayed).any()
    assert torch.all((upd * p)[decayed] >= 0) and torch.all((upd * p)[~decayed] < 0)


# --- the optimizer ---------------------------------------------------------------------------------


def test_groups_cover_every_parameter_once():
    model = small_model()
    groups = param_groups(model)
    ids = [id(p) for g in groups for p in g["params"]]
    assert len(ids) == len(set(ids)) == len(list(model.parameters()))
    for g in groups:
        if g["kind"] == "muon":
            assert len({p.shape for p in g["params"]}) == 1 and g["params"][0].ndim == 2
    wte = next(g for g in groups if g["params"][0] is model.wte.weight)
    assert wte["lr"] == pytest.approx(0.3 * (64 / 768) ** -0.5)


def test_rejects_bad_groups():
    a, b = torch.nn.Parameter(torch.zeros(4, 4)), torch.nn.Parameter(torch.zeros(4, 8))
    with pytest.raises(ValueError):
        MuonAdamW([dict(kind="muon", params=[a, b], lr=0.1, momentum=0.9, beta2=0.9, ns_steps=5, weight_decay=0)])
    with pytest.raises(ValueError):
        MuonAdamW([dict(kind="sgd", params=[a], lr=0.1)])


def test_muon_adamw_trains_a_tiny_model():
    torch.manual_seed(0)
    model = small_model()
    opt = build_optimizer(model, compile=False)
    idx = torch.randint(0, V, (4, 65))
    x, y = idx[:, :-1].contiguous(), idx[:, 1:].contiguous()
    losses = []
    for _ in range(40):
        loss = model(x, y)
        losses.append(loss.item())
        loss.backward()
        opt.step()
        model.zero_grad(set_to_none=True)
    assert losses[-1] < 0.6 * losses[0]


def test_resume_from_state_dict_is_exact():
    """Save model and optimizer mid-run, restore into fresh objects: the next steps are identical."""
    torch.manual_seed(0)
    batches = [torch.randint(0, V, (2, 65)) for _ in range(5)]

    def step(model, opt, idx, it):
        apply_schedule(opt, it, 5, 0.2)
        model(idx[:, :-1].contiguous(), idx[:, 1:].contiguous()).backward()
        opt.step()
        model.zero_grad(set_to_none=True)

    model = small_model()
    opt = build_optimizer(model, compile=False, weight_decay=0.2)
    for it in range(3):
        step(model, opt, batches[it], it)
    saved_model, saved_opt = copy.deepcopy(model.state_dict()), copy.deepcopy(opt.state_dict())
    for it in range(3, 5):
        step(model, opt, batches[it], it)

    resumed = small_model(seed=99)  # different weights, overwritten by the checkpoint
    resumed.load_state_dict(saved_model)
    ropt = build_optimizer(resumed, compile=False, weight_decay=0.2)
    ropt.load_state_dict(saved_opt)
    for it in range(3, 5):
        step(resumed, ropt, batches[it], it)
    for (name, a), b in zip(model.state_dict().items(), resumed.state_dict().values()):
        assert torch.equal(a, b), name


# --- schedules and the depth-scaled plan ------------------------------------------------------------


def test_schedules():
    n = 1000
    assert lr_multiplier(0, n) == pytest.approx(1 / 40)
    assert lr_multiplier(39, n) == 1.0 and lr_multiplier(350, n) == 1.0
    assert lr_multiplier(n, n) == pytest.approx(0.05)
    assert lr_multiplier(n - 325, n) == pytest.approx(0.525)  # halfway down the 650-step decay
    long = 10_000  # the decay starts at step 3,500, well after the 400-step momentum warmup
    assert muon_momentum(0, long) == pytest.approx(0.85) and muon_momentum(400, long) == pytest.approx(0.97)
    assert muon_momentum(3500, long) == pytest.approx(0.97) and muon_momentum(long, long) == pytest.approx(0.90)
    assert muon_weight_decay(0, n, 0.2) == pytest.approx(0.2) and muon_weight_decay(n, n, 0.2) == pytest.approx(0.0)


def test_training_plan_matches_nanochat_rules():
    d12, d24 = training_plan(12), training_plan(24)
    assert (d12.total_batch_size, d12.num_iterations, d12.lr_scale, d12.weight_decay) == (524_288, 1995, 1.0, 0.28)
    assert d24.total_batch_size == 1_048_576  # nanochat uses 1M tokens per step at depth 24
    assert d24.num_iterations == 6612 and d24.tokens == 6_933_184_512
    assert d24.lr_scale == pytest.approx(math.sqrt(2))
    assert d24.weight_decay == pytest.approx(0.28 * math.sqrt(2) * (9.5 * 110_100_912) / (9.5 * 729_810_624), rel=1e-6)


@pytest.mark.skipif(not os.environ.get("TRACK3_NANOCHAT"), reason="set TRACK3_NANOCHAT to a nanochat clone at 92d63d4")
def test_same_steps_as_nanochat_optimizer():
    """Same weights, same batches, same schedule: nanochat's optimizer and ours stay identical."""
    sys.path.insert(0, os.environ["TRACK3_NANOCHAT"])
    import torch._dynamo

    torch._dynamo.config.disable = True  # run nanochat's compiled kernels eagerly on CPU
    try:
        from nanochat.gpt import GPT as NanoGPT, GPTConfig as NanoConfig

        torch.manual_seed(0)
        ref = NanoGPT(NanoConfig(sequence_len=64, vocab_size=V, n_layer=4, n_head=4, n_kv_head=2, n_embd=64,
                                 window_pattern="SSL"), pad_vocab_size_to=1)
        ref.init_weights()
        rename = lambda sd: {k.replace("transformer.wte", "wte").replace("transformer.h.", "blocks."): v for k, v in sd.items()}
        ours = small_model()
        ours.load_state_dict(rename(ref.state_dict()))
        lrs = dict(unembedding_lr=0.008, embedding_lr=0.3, matrix_lr=0.02, scalar_lr=0.5, weight_decay=0.2)
        ref_opt, our_opt = ref.setup_optimizer(**lrs), build_optimizer(ours, compile=False, **lrs)
        torch.manual_seed(1)
        for it in range(6):
            idx = torch.randint(0, V, (4, 65))
            x, y = idx[:, :-1].contiguous(), idx[:, 1:].contiguous()
            for model, opt in ((ref, ref_opt), (ours, our_opt)):
                apply_schedule(opt, it, 6, 0.2)
                model(x, y).backward()
                opt.step()
                model.zero_grad(set_to_none=True)
            for name, p in ours.state_dict().items():
                assert torch.equal(p, rename(ref.state_dict())[name]), (it, name)
    finally:
        torch._dynamo.config.disable = False
