"""Optimizasyon: kendi Muon uygulamamiz, AdamW gruplari ve WSD ogrenme hizi."""
from __future__ import annotations

import torch

from .model import GPT


def newton_schulz(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """G'yi yaklasik dik (orthogonal) matrise cevirir (Muon'un cekirdegi)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    transposed = G.size(-2) > G.size(-1)
    if transposed:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.mT
    return X


class Muon(torch.optim.Optimizer):
    """MomentUm Orthogonalized by Newton-schulz; sadece 2B gizli matrisler icin."""

    def __init__(self, params, lr=0.02, momentum=0.95, nesterov=True, weight_decay=0.0, ns_steps=5):
        super().__init__(params, dict(lr=lr, momentum=momentum, nesterov=nesterov,
                                      weight_decay=weight_decay, ns_steps=ns_steps))

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            mom = group["momentum"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p.grad)
                buf = state["momentum_buffer"]
                buf.lerp_(p.grad, 1 - mom)
                g = p.grad.lerp(buf, mom) if group["nesterov"] else buf
                g = newton_schulz(g, group["ns_steps"])
                scale = max(1.0, p.size(-2) / p.size(-1)) ** 0.5
                if group["weight_decay"]:
                    p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(g.to(p.dtype), alpha=-group["lr"] * scale)


def build_optimizers(model: GPT, kind: str, cfg: dict) -> list[torch.optim.Optimizer]:
    """kind: 'muon' (matrisler Muon, digerleri AdamW) veya 'adamw' (hepsi AdamW)."""
    emb = model.tok_emb.weight
    matrices = [p for n, p in model.named_parameters() if p.ndim == 2 and p is not emb]
    vectors = [p for p in model.parameters() if p.ndim < 2]
    fused = next(model.parameters()).is_cuda
    if kind == "muon":
        adam_groups = [
            dict(params=[emb], lr=cfg["embed_lr"], weight_decay=0.0),
            dict(params=vectors, lr=cfg["embed_lr"], weight_decay=0.0),
        ]
        muon = Muon(matrices, lr=cfg["matrix_lr"], momentum=cfg["momentum"],
                    weight_decay=cfg.get("weight_decay", 0.0))
        adam = torch.optim.AdamW(adam_groups, betas=(0.9, 0.95), eps=1e-8, fused=fused)
        opts = [muon, adam]
    elif kind == "adamw":
        groups = [
            dict(params=matrices, lr=cfg["lr"], weight_decay=cfg["weight_decay"]),
            dict(params=[emb], lr=cfg["embed_lr"], weight_decay=0.0),
            dict(params=vectors, lr=cfg["embed_lr"], weight_decay=0.0),
        ]
        opts = [torch.optim.AdamW(groups, betas=tuple(cfg["betas"]), eps=1e-8, fused=fused)]
    else:
        raise ValueError(f"Bilinmeyen optimizer: {kind}")
    for opt in opts:
        for g in opt.param_groups:
            g["base_lr"] = g["lr"]
    return opts


def lr_multiplier(step: int, total: int, warmup: int, decay_frac: float, final_frac: float = 0.0) -> float:
    """WSD: isinma -> sabit -> son decay_frac kisminda dogrusal dusus."""
    if step < warmup:
        return (step + 1) / warmup
    decay_start = int(total * (1 - decay_frac))
    if step < decay_start:
        return 1.0
    progress = (step - decay_start) / max(1, total - decay_start)
    return 1.0 - (1.0 - final_frac) * min(1.0, progress)


def set_lr(opts: list[torch.optim.Optimizer], mult: float):
    for opt in opts:
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * mult
