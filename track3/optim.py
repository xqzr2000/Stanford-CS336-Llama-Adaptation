"""Track 3's optimizer: Muon for the weight matrices, AdamW for everything else.

Written for this project with nanochat's ``nanochat/optim.py`` (commit 92d63d4,
itself adapted from Keller Jordan's modded-nanogpt) as the reference.

**AdamW** updates the embeddings, the output head and the learned scalars: each
weight gets its own step size from running averages of its gradient and squared
gradient.

**Muon** updates every 2-D matrix inside the Transformer blocks. It keeps a
momentum of the gradient, like SGD, but instead of stepping along that momentum
directly it steps along the nearest *orthogonal* matrix to it: same row and
column spaces, every singular value set to about 1. A gradient is usually
dominated by a few directions; orthogonalising gives the rarer directions an
equal share of the step. nanochat's version adds four refinements, all kept here:

1. *MuonEq*: rescale every row to the same norm before orthogonalising.
2. *Polar Express*: orthogonalise with 5 steps of a polynomial iteration tuned
   for speed (arXiv 2505.16932), instead of the classic Newton-Schulz one.
3. *Muon+*: rescale the result to the norm of an exactly orthogonal matrix.
4. *NorMuon*: a per-row (or per-column) running average of the update's squared
   size, used to even out the scale across neurons (arXiv 2510.05491).

Weight decay on the matrices is *cautious*: it only shrinks a weight when the
update already pushes it the same way.

This file handles one process. Part 3 of Phase 2 adds the multi-GPU version,
which shards the optimizer state across the 8 GPUs, as nanochat does.
"""

from __future__ import annotations

import torch
import torch.distributed as dist
from torch import Tensor

# Polar Express coefficients for 5 iterations (safety factor 2e-2, cushion 2), from arXiv 2505.16932.
POLAR_EXPRESS_COEFFS = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]


def adamw_update(p: Tensor, grad: Tensor, exp_avg: Tensor, exp_avg_sq: Tensor,
                 step: Tensor, lr: Tensor, beta1: Tensor, beta2: Tensor, eps: Tensor, wd: Tensor) -> None:
    """One AdamW step, in place. The math runs in float32 even for bfloat16 embeddings.

    The hyperparameters are 0-D tensors so that ``torch.compile`` doesn't recompile
    every time the learning rate changes.
    """
    p32, m, v, g = p.float(), exp_avg.float(), exp_avg_sq.float(), grad.float()
    p32.mul_(1 - lr * wd)  # decoupled weight decay, before the update
    m.lerp_(g, 1 - beta1)
    v.lerp_(g.square(), 1 - beta2)
    denom = (v / (1 - beta2**step)).sqrt() + eps
    p32.add_(m / denom, alpha=-(lr / (1 - beta1**step)))
    p.copy_(p32)
    exp_avg.copy_(m)
    exp_avg_sq.copy_(v)


def orthogonalize(X: Tensor, steps: int = 5) -> Tensor:
    """Approximately the nearest orthogonal matrix to each matrix in X (shape (..., m, n)).

    Scales X so its singular values are below 1, then applies the Polar Express
    polynomials, which push every singular value towards 1 (they end roughly in
    0.5-1.5, which works as well as exactly 1). Works on the short side, so the
    small Gram matrix is min(m, n) square.
    """
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.01 + 1e-6)
    tall = X.size(-2) > X.size(-1)
    for a, b, c in POLAR_EXPRESS_COEFFS[:steps]:
        if tall:
            A = X.mT @ X
            X = a * X + X @ (b * A + c * (A @ A))
        else:
            A = X @ X.mT
            X = a * X + (b * A + c * (A @ A)) @ X
    return X


def muon_update(grads: Tensor, params: Tensor, momentum_buffer: Tensor, second_momentum_buffer: Tensor,
                momentum: Tensor, lr: Tensor, wd: Tensor, beta2: Tensor, ns_steps: int, red_dim: int,
                ortho_dtype: torch.dtype | None) -> None:
    """One Muon step for a stack of same-shaped matrices (K, m, n), in place on ``params``.

    ``grads`` is overwritten. ``red_dim`` is the dimension NorMuon averages over:
    -1 (per row) for tall or square matrices, -2 (per column) for wide ones.
    """
    # Nesterov momentum: blend the gradient into the buffer, then look one step ahead.
    mom = momentum.to(grads.dtype)
    momentum_buffer.lerp_(grads, 1 - mom)
    g = grads.lerp_(momentum_buffer, mom)

    X = g.to(ortho_dtype) if ortho_dtype is not None else g

    # MuonEq: every row to the mean row norm.
    target = X.float().norm(dim=(-2, -1), keepdim=True) / (X.size(-2) ** 0.5)
    row_norm = X.float().norm(dim=-1, keepdim=True).clamp_min(1e-6)
    X = X * (target / row_norm).to(X.dtype)

    g = orthogonalize(X, ns_steps).to(params.dtype)

    # Muon+: snap the Frobenius norm to sqrt(min(m, n)), that of an exactly orthogonal matrix.
    target_norm = min(g.size(-2), g.size(-1)) ** 0.5
    g = g * (target_norm / g.float().norm(dim=(-2, -1), keepdim=True).clamp_min(1e-6)).to(g.dtype)

    # NorMuon: divide by a running RMS per row (or column), then restore the overall norm.
    v_mean = g.float().square().mean(dim=red_dim, keepdim=True)
    n_red = g.size(red_dim)
    v_norm = (v_mean.sum(dim=(-2, -1), keepdim=True) * n_red).sqrt()
    second_momentum_buffer.lerp_(v_mean.to(second_momentum_buffer.dtype), 1 - beta2.to(g.dtype))
    step_size = second_momentum_buffer.clamp_min(1e-10).rsqrt()
    v_norm_new = ((v_mean * n_red) * step_size.float().square()).sum(dim=(-2, -1), keepdim=True).sqrt()
    g = g * (step_size * (v_norm / v_norm_new.clamp_min(1e-10))).to(g.dtype)

    # Cautious weight decay: decay only where the update and the weight have the same sign.
    lr_, wd_ = lr.to(g.dtype), wd.to(g.dtype)
    mask = (g * params) >= 0
    params.sub_(lr_ * g + lr_ * wd_ * params * mask)


class MuonAdamW(torch.optim.Optimizer):
    """Muon for groups with ``kind='muon'``, AdamW for groups with ``kind='adamw'``.

    AdamW groups: ``lr``, ``betas``, ``eps``, ``weight_decay``. Muon groups:
    ``lr``, ``momentum``, ``beta2``, ``ns_steps``, ``weight_decay``, and all their
    parameters must have the same shape (they are stacked and updated together).
    ``ortho_dtype`` is the dtype the orthogonalisation runs in: bfloat16 on GPUs, or
    None to keep the parameters' own dtype.
    """

    def __init__(self, param_groups: list[dict], ortho_dtype: torch.dtype | None = None, compile: bool = False):
        for g in param_groups:
            if g.get("kind") not in ("adamw", "muon"):
                raise ValueError(f"every group needs kind='adamw' or 'muon', got {g.get('kind')!r}")
            if g["kind"] == "muon" and len({p.shape for p in g["params"]}) != 1:
                raise ValueError("all parameters in a Muon group must have the same shape")
            if g["kind"] == "muon" and g["params"][0].ndim != 2:
                raise ValueError("Muon updates 2-D matrices only")
        super().__init__(param_groups, defaults={})
        self.ortho_dtype = ortho_dtype
        fullgraph = dict(dynamic=False, fullgraph=True)
        self._adamw = torch.compile(adamw_update, **fullgraph) if compile else adamw_update
        self._muon = torch.compile(muon_update, **fullgraph) if compile else muon_update
        # 0-D CPU tensors for the hyperparameters (refilled every step; see adamw_update).
        self._t = {k: torch.tensor(0.0) for k in ("step", "lr", "b1", "b2", "eps", "wd", "mom", "mlr", "mwd", "mb2")}

    @torch.no_grad()
    def step(self, closure=None):
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            raise NotImplementedError("multi-process training arrives in part 3 (track3/distributed)")
        t = self._t
        for group in self.param_groups:
            if group["kind"] == "adamw":
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    state = self.state[p]
                    if not state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    state["step"] += 1
                    t["step"].fill_(state["step"]); t["lr"].fill_(group["lr"])
                    t["b1"].fill_(group["betas"][0]); t["b2"].fill_(group["betas"][1])
                    t["eps"].fill_(group["eps"]); t["wd"].fill_(group["weight_decay"])
                    self._adamw(p, p.grad, state["exp_avg"], state["exp_avg_sq"],
                                t["step"], t["lr"], t["b1"], t["b2"], t["eps"], t["wd"])
            else:
                params = group["params"]
                if any(p.grad is None for p in params):
                    continue
                rows, cols = params[0].shape
                state = self.state[params[0]]  # one state per group, kept on its first parameter
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros(len(params), rows, cols, dtype=params[0].dtype, device=params[0].device)
                    shape = (len(params), rows, 1) if rows >= cols else (len(params), 1, cols)
                    state["second_momentum_buffer"] = torch.zeros(shape, dtype=params[0].dtype, device=params[0].device)
                stacked = torch.stack(params)
                t["mom"].fill_(group["momentum"]); t["mb2"].fill_(group["beta2"])
                t["mlr"].fill_(group["lr"] * max(1.0, rows / cols) ** 0.5)  # tall matrices get a larger step
                t["mwd"].fill_(group["weight_decay"])
                self._muon(torch.stack([p.grad for p in params]), stacked, state["momentum_buffer"],
                           state["second_momentum_buffer"], t["mom"], t["mlr"], t["mwd"], t["mb2"],
                           group["ns_steps"], -1 if rows >= cols else -2, self.ortho_dtype)
                torch._foreach_copy_(params, list(stacked.unbind(0)))


# nanochat's base_train.py defaults (before the batch-size learning-rate scaling in track3/schedule.py).
EMBEDDING_LR = 0.3
UNEMBEDDING_LR = 0.008
MATRIX_LR = 0.02
SCALAR_LR = 0.5
WEIGHT_DECAY = 0.28


def param_groups(model, embedding_lr=EMBEDDING_LR, unembedding_lr=UNEMBEDDING_LR, matrix_lr=MATRIX_LR,
                 scalar_lr=SCALAR_LR, weight_decay=0.0) -> list[dict]:
    """Which optimizer, learning rate and betas each part of the model gets (nanochat's setup_optimizer).

    The AdamW learning rates were tuned at width 768 and scale as 1/sqrt(width).
    """
    scale = (model.config.n_embd / 768) ** -0.5
    adam = dict(kind="adamw", eps=1e-10)
    groups = [
        dict(adam, params=[model.lm_head.weight], lr=unembedding_lr * scale, betas=(0.8, 0.96), weight_decay=0.01),
        dict(adam, params=[model.wte.weight], lr=embedding_lr * scale, betas=(0.8, 0.995), weight_decay=0.001),
        dict(adam, params=list(model.value_embeds.parameters()), lr=embedding_lr * scale * 0.5, betas=(0.8, 0.995), weight_decay=0.01),
        dict(adam, params=[model.resid_lambdas], lr=scalar_lr * 0.01, betas=(0.8, 0.95), weight_decay=0.05),
        dict(adam, params=[model.x0_lambdas], lr=scalar_lr, betas=(0.96, 0.95), weight_decay=0.0),
        dict(adam, params=[model.smear_gate.weight, model.smear_lambda, model.backout_lambda], lr=0.2, betas=(0.8, 0.95), weight_decay=0.0),
    ]
    matrices = list(model.blocks.parameters())
    for shape in sorted({p.shape for p in matrices}):
        groups.append(dict(kind="muon", params=[p for p in matrices if p.shape == shape], lr=matrix_lr,
                           momentum=0.95, ns_steps=5, beta2=0.9, weight_decay=weight_decay))
    covered = sum(len(g["params"]) for g in groups)
    if covered != len(list(model.parameters())):
        raise AssertionError("optimizer groups don't cover every parameter exactly once")
    for g in groups:
        g["initial_lr"] = g["lr"]
    return groups


def build_optimizer(model, compile: bool | None = None, **lrs) -> MuonAdamW:
    """The optimizer for ``model``. Orthogonalises in bfloat16 when the model computes in bfloat16."""
    if compile is None:
        compile = torch.cuda.is_available() and model.wte.weight.is_cuda
    ortho = torch.bfloat16 if model.config.dtype == torch.bfloat16 else None
    return MuonAdamW(param_groups(model, **lrs), ortho_dtype=ortho, compile=compile)
