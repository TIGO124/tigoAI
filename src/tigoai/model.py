"""TigoAI modeli: decoder-only transformer, sifirdan PyTorch ile.

RoPE, RMSNorm (pre-norm), SwiGLU, QK-norm, bias yok, bagli embedding.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class ModelConfig:
    vocab_size: int = 32768
    seq_len: int = 1024
    n_layer: int = 12
    n_head: int = 12
    d_model: int = 768
    d_ff: int = 2048
    rope_base: float = 10000.0
    norm_eps: float = 1e-6

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_head

    def to_dict(self) -> dict:
        return asdict(self)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * self.weight.float()).to(dtype)


def rope_tables(n_pos: int, head_dim: int, base: float) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    freqs = torch.outer(torch.arange(n_pos, dtype=torch.float32), inv_freq)
    return freqs.cos(), freqs.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: (B, H, T, hd); cos/sin: (T, hd/2)."""
    half = x.size(-1) // 2
    x1, x2 = x[..., :half].float(), x[..., half:].float()
    out = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.to(x.dtype)


class KVCache:
    """Uretim icin anahtar/deger onbellegi. Tamponlar ilk kullanimda ayrilir."""

    def __init__(self, n_layer: int, max_len: int):
        self.n_layer, self.max_len = n_layer, max_len
        self.k: torch.Tensor | None = None
        self.v: torch.Tensor | None = None
        self.pos = 0

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor):
        B, H, T, D = k.shape
        if self.k is None:
            shape = (self.n_layer, B, H, self.max_len, D)
            self.k = torch.zeros(shape, dtype=k.dtype, device=k.device)
            self.v = torch.zeros(shape, dtype=v.dtype, device=v.device)
        start = self.pos
        if start + T > self.max_len:
            raise ValueError("KV onbellegi doldu (baglam uzunlugu asildi)")
        self.k[layer, :, :, start : start + T] = k
        self.v[layer, :, :, start : start + T] = v
        return self.k[layer, :, :, : start + T], self.v[layer, :, :, : start + T], start


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.d_model
        self.n_head, self.head_dim = cfg.n_head, cfg.head_dim
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, d, bias=False)
        self.wv = nn.Linear(d, d, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        self.q_norm = RMSNorm(cfg.head_dim, cfg.norm_eps)
        self.k_norm = RMSNorm(cfg.head_dim, cfg.norm_eps)

    def forward(self, x, cos, sin, cache: KVCache | None = None, layer: int = 0):
        B, T, C = x.shape
        q = self.wq(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        q, k = self.q_norm(q), self.k_norm(k)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if cache is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            k, v, pos = cache.update(layer, k, v)
            if T == 1:
                y = F.scaled_dot_product_attention(q, k, v)
            elif pos == 0:
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            else:
                mask = torch.ones(T, pos + T, dtype=torch.bool, device=x.device).tril(diagonal=pos)
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.wo(y)


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.w1 = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)  # kapi
        self.w3 = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)  # yukari
        self.w2 = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)  # asagi

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = Attention(cfg)
        self.mlp_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.mlp = MLP(cfg)

    def forward(self, x, cos, sin, cache=None, layer=0):
        x = x + self.attn(self.attn_norm(x), cos, sin, cache, layer)
        return x + self.mlp(self.mlp_norm(x))


def _ce_sum(h: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    logits = F.linear(h, weight).float()
    return F.cross_entropy(logits, targets, ignore_index=-1, reduction="sum")


class GPT(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # bagli embedding
        cos, sin = rope_tables(cfg.seq_len, cfg.head_dim, cfg.rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init_weights)
        out_std = 0.02 / math.sqrt(2 * cfg.n_layer)
        for blk in self.blocks:
            nn.init.normal_(blk.attn.wo.weight, mean=0.0, std=out_std)
            nn.init.normal_(blk.mlp.w2.weight, mean=0.0, std=out_std)

    @staticmethod
    def _init_weights(m: nn.Module):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def flops_per_token(self) -> float:
        c = self.cfg
        return 6 * self.n_params() + 12 * c.n_layer * c.d_model * c.seq_len

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        cache: KVCache | None = None,
        last_only: bool = False,
        reduction: str = "mean",
        loss_chunk: int = 4096,
    ):
        B, T = idx.shape
        pos = cache.pos if cache is not None else 0
        if pos + T > self.rope_cos.size(0):
            raise ValueError(f"Baglam uzunlugu asildi: {pos + T} > {self.rope_cos.size(0)}")
        cos, sin = self.rope_cos[pos : pos + T], self.rope_sin[pos : pos + T]
        x = self.tok_emb(idx)
        for i, blk in enumerate(self.blocks):
            x = blk(x, cos, sin, cache, i)
        if cache is not None:
            cache.pos += T
        x = self.norm(x)
        if targets is None:
            h = x[:, -1:, :] if last_only else x
            return self.lm_head(h).float()
        # Kayip parca parca hesaplanir: 32K sozlukte tum logitleri ayni anda tutmak VRAM'i doldurur.
        h, t = x.reshape(-1, x.size(-1)), targets.reshape(-1)
        total = x.new_zeros((), dtype=torch.float32)
        for s in range(0, h.size(0), loss_chunk):
            hs, ts = h[s : s + loss_chunk], t[s : s + loss_chunk]
            if self.training and torch.is_grad_enabled():
                total = total + checkpoint(_ce_sum, hs, self.lm_head.weight, ts, use_reentrant=False)
            else:
                total = total + _ce_sum(hs, self.lm_head.weight, ts)
        if reduction == "sum":
            return total
        return total / (t != -1).sum().clamp(min=1)


def save_model_file(model: GPT, path: str | Path, meta: dict) -> None:
    """Sohbet/uretim icin hafif model dosyasi (bf16 agirliklar + ayar + bilgi)."""
    sd = {k: v.detach().to(torch.bfloat16).cpu() for k, v in model.state_dict().items() if k != "lm_head.weight"}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"format": "tigoai-1", "model_config": model.cfg.to_dict(), "state_dict": sd, "meta": meta}, tmp)
    os.replace(tmp, path)
    info = {"model_config": model.cfg.to_dict(), "meta": meta}
    path.with_suffix(".json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")


def load_model_file(path: str | Path, device: str = "cpu", dtype: torch.dtype = torch.bfloat16) -> GPT:
    obj = torch.load(path, map_location="cpu", weights_only=True)
    model = GPT(ModelConfig(**obj["model_config"]))
    sd = {k: v.float() for k, v in obj["state_dict"].items()}
    sd["lm_head.weight"] = sd["tok_emb.weight"]
    model.load_state_dict(sd)
    model.meta = obj.get("meta", {})
    model = model.to(device=device, dtype=dtype)
    model.rope_cos = model.rope_cos.float()  # RoPE tablolari hassasiyet icin fp32 kalir
    model.rope_sin = model.rope_sin.float()
    return model.eval()


def sample_next(
    logits: torch.Tensor,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float = 1.0,
    rep_penalty: float = 1.0,
    recent: list[int] | None = None,
    generator: torch.Generator | None = None,
) -> int:
    """Tek bir sonraki tokeni secer. logits: (V,) float."""
    logits = logits.clone()
    if rep_penalty != 1.0 and recent:
        ids = torch.tensor(sorted(set(recent)), device=logits.device)
        vals = logits[ids]
        logits[ids] = torch.where(vals > 0, vals / rep_penalty, vals * rep_penalty)
    if temperature <= 0:
        return int(torch.argmax(logits))
    logits = logits / temperature
    if 0 < top_k < logits.size(-1):
        kth = torch.topk(logits, top_k).values[-1]
        logits[logits < kth] = float("-inf")
    probs = torch.softmax(logits, dim=-1)
    if top_p < 1.0:
        sp, si = torch.sort(probs, descending=True)
        cum = torch.cumsum(sp, dim=-1)
        sp[(cum - sp) > top_p] = 0.0
        probs = torch.zeros_like(probs).scatter_(0, si, sp)
        probs = probs / probs.sum()
    return int(torch.multinomial(probs, 1, generator=generator))


@torch.no_grad()
def generate(
    model: GPT,
    ids: list[int],
    max_new_tokens: int,
    stop_ids: set[int] | None = None,
    **sampling,
):
    """KV onbellekli uretim; her yeni token id'sini sirayla verir (generator)."""
    device = model.rope_cos.device
    budget = model.cfg.seq_len - len(ids)
    max_new_tokens = min(max_new_tokens, budget)
    if max_new_tokens <= 0:
        return
    cache = KVCache(model.cfg.n_layer, model.cfg.seq_len)
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    logits = model(idx, cache=cache, last_only=True)[0, -1]
    recent = list(ids[-64:])
    for _ in range(max_new_tokens):
        nxt = sample_next(logits, recent=recent, **sampling)
        if stop_ids and nxt in stop_ids:
            return
        yield nxt
        recent.append(nxt)
        if len(recent) > 128:
            recent = recent[-128:]
        if cache.pos >= model.cfg.seq_len:
            return
        logits = model(torch.tensor([[nxt]], dtype=torch.long, device=device), cache=cache, last_only=True)[0, -1]
