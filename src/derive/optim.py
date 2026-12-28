"""Pure PyTorch Muon optimizer (MomentUm Orthogonalized by Newton-Schulz).

Applies 5-step quintic Newton-Schulz orthogonalization to momentum updates of 2D hidden
weight matrices while falling back to standard AdamW for embeddings, LM head, and 1D norms.
Zero external dependencies; supports controlled AdamW vs. Muon ablations in derive.
"""

from __future__ import annotations

import torch
from torch.optim import Optimizer


def zeropower_via_newtonschulz5(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Approximate the nearest semi-orthogonal matrix UV^T to 2D matrix G via 5 Newton-Schulz iterations.

    Uses the standard quintic coefficients (a=3.4445, b=-4.7750, c=2.0315) from Keller Jordan's Muon.
    """
    assert g.ndim == 2, f"Expected 2D gradient tensor, got shape {tuple(g.shape)}"
    a, b, c = (3.4445, -4.7750, 2.0315)
    x = g.float()
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.T

    # Normalize spectral norm upper bound (Frobenius norm) <= 1 so iteration converges
    x = x / (x.norm() + eps)
    for _ in range(steps):
        a_mat = x @ x.T
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x

    if transposed:
        x = x.T
    return x.to(g.dtype)


class MuonAdamW(Optimizer):
    """Hybrid Muon + AdamW optimizer for modern Transformers.

    Parameter groups must tag `use_muon=True` for 2D hidden Transformer matrices
    (Q/K/V/O attention projections and SwiGLU gate/up/down matrices) and `use_muon=False`
    for token embeddings / tied LM head / RMSNorm weights.
    """

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        muon_lr: float = 1e-2,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.05,
    ) -> None:
        defaults = dict(
            lr=lr,
            muon_lr=muon_lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            use_muon=False,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            use_muon = bool(group.get("use_muon", False))
            wd = group["weight_decay"]

            if use_muon:
                lr = group["muon_lr"]
                beta = group["momentum"]
                nesterov = group["nesterov"]
                ns_steps = group["ns_steps"]

                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(g)
                    buf = state["momentum_buffer"]
                    buf.mul_(beta).add_(g)
                    update_in = g.add(buf, alpha=beta) if nesterov else buf
                    orth = zeropower_via_newtonschulz5(update_in, steps=ns_steps)
                    # Aspect-ratio scaling keeps RMS update magnitude invariant across rectangular shapes
                    scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(orth, alpha=-lr * scale)
            else:
                lr = group["lr"]
                beta1, beta2 = group["betas"]
                eps = group["eps"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if "step" not in state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(g)
                        state["exp_avg_sq"] = torch.zeros_like(g)
                    state["step"] += 1
                    m, v = state["exp_avg"], state["exp_avg_sq"]
                    m.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                    bc1 = 1.0 - beta1 ** state["step"]
                    bc2 = 1.0 - beta2 ** state["step"]
                    step_size = lr / bc1
                    denom = (v.sqrt() / (bc2 ** 0.5)).add_(eps)
                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.addcdiv_(m, denom, value=-step_size)

        return loss


def build_optimizer(
    model: torch.nn.Module,
    name: str = "adamw",
    lr: float = 1.5e-3,
    muon_lr: float = 1e-2,
    weight_decay: float = 0.05,
) -> Optimizer:
    """Create AdamW or hybrid MuonAdamW optimizer with proper parameter grouping."""
    name = name.strip().lower()
    if name == "adamw":
        decay = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
        nodecay = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
        return torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": weight_decay},
                {"params": nodecay, "weight_decay": 0.0},
            ],
            lr=lr,
            betas=(0.9, 0.95),
        )

    if name == "muon":
        muon_params = []
        adam_decay = []
        adam_nodecay = []
        seen: set[int] = set()
        for pname, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            is_emb = "tok_emb" in pname or "lm_head" in pname
            if p.ndim == 2 and not is_emb:
                muon_params.append(p)
            elif p.ndim >= 2:
                adam_decay.append(p)
            else:
                adam_nodecay.append(p)

        return MuonAdamW(
            [
                {"params": muon_params, "use_muon": True, "muon_lr": muon_lr, "weight_decay": weight_decay},
                {"params": adam_decay, "use_muon": False, "lr": lr, "weight_decay": weight_decay},
                {"params": adam_nodecay, "use_muon": False, "lr": lr, "weight_decay": 0.0},
            ],
            lr=lr,
            muon_lr=muon_lr,
            weight_decay=weight_decay,
        )

    raise ValueError(f"Unknown optimizer {name!r}. Choose 'adamw' or 'muon'.")
