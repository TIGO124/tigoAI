"""On egitim verisi: uint16 .bin dosyalarindan pencere ornekleme.

Her kaynak, seq_len adimli pencerelere bolunur. Pencereler her epoch'ta tohumla
karistirilir; adim numarasi hangi pencerelerin gelecegini tek basina belirler.
Bu yuzden devam etmek icin veri konumu saklamaya gerek yoktur.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch


def open_tokens(path: Path, max_tokens: int | None = None) -> np.ndarray:
    """uint16 token dosyasini esle; max_tokens verilirse sadece ilk max_tokens token eslenir."""
    n = Path(path).stat().st_size // 2
    if max_tokens is not None:
        n = min(n, max_tokens)
    if n <= 0:
        return np.zeros(0, dtype=np.uint16)
    return np.memmap(path, dtype=np.uint16, mode="r", shape=(n,))


class PretrainData:
    def __init__(
        self,
        sources: list[tuple],
        seq_len: int,
        micro_batch: int,
        grad_accum: int,
        seed: int = 1337,
        device: str = "cpu",
        limits: list[int] | None = None,
        grow: bool = False,
    ):
        """sources: (yol, tekrar) ya da (yol, tekrar, en_fazla_token). en_fazla_token verilirse
        dosyanin sadece o kismi eslenir (veri hazirlama hala dosyaya ekliyorsa yarim kismi okumaz).
        limits: kaynak basina en fazla pencere. Devam eden egitimde veri sonradan buyurse
        bile ayni pencere sirasini korumak icin ilk calismadaki sayilar verilir.
        grow: limits sadece alt sinir olur, sonradan eklenen veri de kullanilir. Pencere sayisi
        degisince karistirma sirasi da degisir; bu yuzden veri hazirlama bittiginde bir kez yapilir."""
        self.seq_len, self.micro_batch, self.grad_accum = seq_len, micro_batch, grad_accum
        self.seed, self.device = seed, device
        self.bins, self.n_windows, self.repeats = [], [], []
        for i, (path, repeat, *rest) in enumerate(sources):
            arr = open_tokens(path, rest[0] if rest else None)
            n = (len(arr) - 1) // seq_len
            if limits is not None:
                if i >= len(limits) or n < limits[i]:
                    raise ValueError(f"{path}: veri ilk calismadakinden az ({n} < {limits[i] if i < len(limits) else '?'})")
                if not grow:
                    n = limits[i]
            if n <= 0:
                raise ValueError(f"{path} cok kucuk")
            self.bins.append(arr)
            self.n_windows.append(n)
            self.repeats.append(repeat)
        counts = [n * r for n, r in zip(self.n_windows, self.repeats)]
        self.bounds = np.cumsum([0] + counts)
        self.total = int(self.bounds[-1])
        self._perm_epoch, self._perm = -1, None

    def total_tokens(self) -> int:
        return self.total * self.seq_len

    def _permutation(self, epoch: int) -> np.ndarray:
        if epoch != self._perm_epoch:
            self._perm = np.random.default_rng([self.seed, epoch]).permutation(self.total)
            self._perm_epoch = epoch
        return self._perm

    def window(self, g: int) -> np.ndarray:
        """Global siradaki g. pencere (seq_len + 1 token)."""
        epoch, pos = divmod(g, self.total)
        wid = int(self._permutation(epoch)[pos])
        src = int(np.searchsorted(self.bounds, wid, side="right") - 1)
        local = (wid - int(self.bounds[src])) % self.n_windows[src]
        start = local * self.seq_len
        return np.asarray(self.bins[src][start : start + self.seq_len + 1], dtype=np.int64)

    def batch(self, step: int, micro: int):
        row0 = (step * self.grad_accum + micro) * self.micro_batch
        arr = np.stack([self.window(row0 + i) for i in range(self.micro_batch)])
        t = torch.from_numpy(arr)
        if self.device == "cuda":
            t = t.pin_memory().to(self.device, non_blocking=True)
        x, y = t[:, :-1], t[:, 1:]
        return x, y, x.numel()


class PretrainEval:
    """Sabit dogrulama pencereleri: val_loss (nat/token) ve bpb (bit/bayt)."""

    def __init__(self, val_path: Path, seq_len: int, n_windows: int, batch: int, tokenizer, device: str = "cpu",
                 max_tokens: int | None = None):
        arr = open_tokens(val_path, max_tokens)
        n = min(n_windows, (len(arr) - 1) // seq_len)
        if n <= 0:
            raise ValueError(f"{val_path}: dogrulama verisi yok ya da cok az")
        self.windows = [np.asarray(arr[i * seq_len : i * seq_len + seq_len + 1], dtype=np.int64) for i in range(n)]
        self.batch, self.device = batch, device
        self.n_bytes = sum(len(tokenizer.decode(w[1:].tolist()).encode("utf-8")) for w in self.windows)
        self.n_tokens = sum(len(w) - 1 for w in self.windows)

    def __call__(self, model) -> dict:
        total = 0.0
        for i in range(0, len(self.windows), self.batch):
            t = torch.from_numpy(np.stack(self.windows[i : i + self.batch])).to(self.device)
            total += float(model(t[:, :-1], t[:, 1:], reduction="sum"))
        val_loss = total / self.n_tokens
        return {"val_loss": val_loss, "bpb": total / math.log(2) / max(1, self.n_bytes)}


SAMPLE_PROMPTS = [
    "Türkiye'nin başkenti",
    "Bir varmış bir yokmuş,",
    "Yapay zeka",
    "Sağlıklı yaşam için",
    "İstanbul'da bugün",
]


def make_sampler(tokenizer, max_new_tokens: int = 48):
    from .model import generate

    def sampler(model) -> str:
        g = torch.Generator(device=model.rope_cos.device).manual_seed(0)
        lines = []
        for prompt in SAMPLE_PROMPTS:
            ids = [tokenizer.bos_id] + tokenizer.encode(prompt)
            out = list(generate(model, ids, max_new_tokens, stop_ids={tokenizer.bos_id},
                                temperature=0.8, top_k=50, generator=g))
            lines.append(f"> {prompt}{tokenizer.decode(out)}")
        return "\n".join(lines)

    return sampler
