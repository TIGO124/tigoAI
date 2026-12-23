"""Sohbet ince ayari (SFT): kayip sadece asistan tokenlarinda, %15 on egitim tekrari.

Ornek: python -m tigoai.sft --base models/mini.pt --run mini-sohbet --bitis 08:00
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from . import paths
from .dataset import PretrainData
from .model import ModelConfig, generate
from .tokenizer import TigoTokenizer
from .train import parse_deadline, pretrain_sources
from .trainer import RunConfig, Trainer, default_compile

REPLAY_BLOCK, REPLAY_ROWS = 20, 3  # her 20 satirin 3'u on egitim verisi (%15)

CHAT_SAMPLES = [
    "Merhaba, nasılsın?",
    "Türkiye'nin başkenti neresidir?",
    "Bana kısa bir hikâye anlatır mısın?",
    "Sağlıklı beslenmek için üç öneri verir misin?",
]


def read_convs(path: Path) -> list[list[dict]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line)["messages"] for line in f if line.strip()]


def tokenize_convs(tok: TigoTokenizer, convs: list[list[dict]], max_len: int):
    """Her sohbeti (ids, mask) yapar; sigmayanlari tur sinirindan kirpar, ilk tur bile sigmazsa atar."""
    texts = [m["content"] for c in convs for m in c]
    encoded = iter(tok.encode_batch(texts))
    out, dropped = [], 0
    for conv in convs:
        ids, mask = [tok.bos_id], [0]
        cut = None
        for i, m in enumerate(conv):
            content = next(encoded)
            is_asst = m["role"] == "assistant"
            ids += [tok.assistant_id if is_asst else tok.user_id] + content + [tok.end_id]
            mask += [0] + [int(is_asst)] * len(content) + [int(is_asst)]
            if is_asst and len(ids) <= max_len:
                cut = len(ids)
        if cut is None:
            dropped += 1
            continue
        out.append((np.asarray(ids[:cut], dtype=np.int64), np.asarray(mask[:cut], dtype=np.int64)))
    return out, dropped


def pack(items: list, seq_len: int, order) -> list[list[int]]:
    rows, cur, cur_len = [], [], 0
    for i in order:
        n = len(items[i][0])
        if cur and cur_len + n > seq_len + 1:
            rows.append(cur)
            cur, cur_len = [], 0
        cur.append(int(i))
        cur_len += n
    if cur:
        rows.append(cur)
    return rows


class SFTData:
    def __init__(self, items, seq_len, micro_batch, grad_accum, epochs, pad_id,
                 replay: PretrainData | None = None, seed: int = 1337, device: str = "cpu",
                 replay_rows: int = REPLAY_ROWS):
        if not 0 <= replay_rows < REPLAY_BLOCK:
            raise ValueError(f"replay_rows 0..{REPLAY_BLOCK - 1} olmali: {replay_rows}")
        self.items, self.seq_len, self.pad_id = items, seq_len, pad_id
        self.micro_batch, self.grad_accum, self.replay, self.device = micro_batch, grad_accum, replay, device
        self.replay_rows = replay_rows
        self.rows = []
        for epoch in range(epochs):
            self.rows += pack(items, seq_len, np.random.default_rng([seed, epoch]).permutation(len(items)))
        n = len(self.rows)
        if replay is None:
            self.total_rows = n
        else:
            per = REPLAY_BLOCK - replay_rows
            self.total_rows = (n // per) * REPLAY_BLOCK + ((replay_rows + n % per) if n % per else 0)

    def row(self, g: int) -> tuple[np.ndarray, np.ndarray]:
        if self.replay is not None:
            block, k = divmod(g, REPLAY_BLOCK)
            if k < self.replay_rows:
                w = self.replay.window(block * self.replay_rows + k)
                return w[:-1], w[1:].copy()
            g = block * (REPLAY_BLOCK - self.replay_rows) + (k - self.replay_rows)
        ids = np.full(self.seq_len + 1, self.pad_id, dtype=np.int64)
        mask = np.zeros(self.seq_len + 1, dtype=np.int64)
        pos = 0
        for i in self.rows[g % len(self.rows)]:
            a, m = self.items[i]
            ids[pos : pos + len(a)], mask[pos : pos + len(a)] = a, m
            pos += len(a)
        y = ids[1:].copy()
        y[mask[1:] == 0] = -1
        return ids[:-1], y

    def batch(self, step: int, micro: int):
        g0 = (step * self.grad_accum + micro) * self.micro_batch
        xs, ys = zip(*(self.row(g0 + i) for i in range(self.micro_batch)))
        x, y = torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))
        n = int((y != -1).sum())
        if self.device == "cuda":
            x, y = x.pin_memory().to("cuda", non_blocking=True), y.pin_memory().to("cuda", non_blocking=True)
        return x, y, n


class SFTEval:
    def __init__(self, data: SFTData, max_rows: int = 256):
        self.data, self.n = data, min(max_rows, len(data.rows))

    def __call__(self, model) -> dict:
        total, count, mb = 0.0, 0, self.data.micro_batch
        for s in range(0, self.n, mb):
            xs, ys = zip(*(self.data.row(g) for g in range(s, min(s + mb, self.n))))
            x = torch.from_numpy(np.stack(xs)).to(self.data.device)
            y = torch.from_numpy(np.stack(ys)).to(self.data.device)
            total += float(model(x, y, reduction="sum"))
            count += int((y != -1).sum())
        return {"val_loss": total / max(1, count)}


def make_chat_sampler(tok: TigoTokenizer, prompts=CHAT_SAMPLES, max_new_tokens: int = 96):
    def sampler(model) -> str:
        g = torch.Generator(device=model.rope_cos.device).manual_seed(0)
        out = []
        for p in prompts:
            ids = tok.render_chat([{"role": "user", "content": p}])
            gen = list(generate(model, ids, max_new_tokens, stop_ids={tok.end_id}, temperature=0.7,
                                top_p=0.9, top_k=0, rep_penalty=1.1, generator=g))
            out.append(f"S: {p}\nC: {tok.decode(gen)}")
        return "\n\n".join(out)

    return sampler


def build_sft_trainer(base: str, run: str, epochs: int = 2, optim: str | None = None, lr_scale: float = 0.1,
                      rows_per_step: int = 64, echo: bool = True, max_convs: int | None = None,
                      replay_rows: int = REPLAY_ROWS, data_dir: Path | None = None) -> Trainer:
    base_obj = torch.load(base, map_location="cpu", weights_only=True)
    mcfg = ModelConfig(**base_obj["model_config"])
    meta = base_obj.get("meta", {})
    preset = meta.get("preset", "mini")
    optim = optim or meta.get("optim", "muon")
    del base_obj
    tok = TigoTokenizer(paths.TOKENIZER_PATH)
    pm = paths.model_preset(preset)
    micro = min(pm["train"]["micro_batch"], rows_per_step)
    accum = max(1, rows_per_step // micro)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data_dir = data_dir or paths.SFT_DIR
    train_items, dropped = tokenize_convs(tok, read_convs(data_dir / "train.jsonl")[:max_convs], mcfg.seq_len + 1)
    val_items, _ = tokenize_convs(tok, read_convs(data_dir / "val.jsonl"), mcfg.seq_len + 1)
    replay = PretrainData(pretrain_sources(), mcfg.seq_len, micro, accum, seed=7, device=device)
    data = SFTData(train_items, mcfg.seq_len, micro, accum, epochs, tok.end_id, replay, device=device,
                   replay_rows=replay_rows)
    val = SFTData(val_items, mcfg.seq_len, micro, 1, 1, tok.end_id, None, device=device)
    if echo:
        print(f"SFT: {len(train_items):,} sohbet ({dropped:,} sigmadi) -> {len(data.rows):,} satir x{epochs} epoch "
              f"+ %{100 * replay_rows // REPLAY_BLOCK} tekrar = {data.total_rows:,} satir", flush=True)
    rc = RunConfig(run=run, kind="sft", preset=preset, optim=optim,
                   target_tokens=data.total_rows * mcfg.seq_len, micro_batch=micro,
                   tokens_per_step=micro * accum * mcfg.seq_len, seq_len=mcfg.seq_len,
                   warmup_frac=0.03, min_warmup_steps=20, decay_frac=0.8, lr_scale=lr_scale,
                   eval_every=200, sample_every=400, init_from=str(base), compile=default_compile())
    optim_cfg = paths.load_presets()["optim"][optim]
    return Trainer(rc, mcfg, data, optim_cfg, SFTEval(val), make_chat_sampler(tok), device, echo=echo)


def main(argv: list[str] | None = None) -> str:
    ap = argparse.ArgumentParser(description="TigoAI sohbet ince ayari")
    ap.add_argument("--base", required=True, help="on egitilmis model, or. models/mini.pt")
    ap.add_argument("--run", required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr-scale", type=float, default=0.1)
    ap.add_argument("--bitis")
    ap.add_argument("--yeni", action="store_true")
    ap.add_argument("--en-fazla", type=int, help="sadece ilk N sohbeti kullan (hizli deneme icin)")
    ap.add_argument("--tekrar", type=float, default=REPLAY_ROWS / REPLAY_BLOCK,
                    help=f"on egitim tekrari orani, 0-0.9 arasi ve 1/{REPLAY_BLOCK} katlari (varsayilan 0.15)")
    ap.add_argument("--veri", type=Path, help="train.jsonl ve val.jsonl iceren klasor (varsayilan data/sft)")
    args = ap.parse_args(argv)
    if args.veri is not None and not all((args.veri / f).is_file() for f in ("train.jsonl", "val.jsonl")):
        ap.error(f"--veri klasorunde train.jsonl ve val.jsonl olmali: {args.veri}")
    replay_rows = round(args.tekrar * REPLAY_BLOCK)
    if not 0 <= replay_rows < REPLAY_BLOCK or abs(replay_rows - args.tekrar * REPLAY_BLOCK) > 1e-6:
        ap.error(f"--tekrar 0 ile 0.9 arasinda ve 1/{REPLAY_BLOCK} katlari olmali: {args.tekrar}")
    if not 0 < args.lr_scale <= 1:
        ap.error(f"--lr-scale 0 ile 1 arasinda olmali: {args.lr_scale}")
    if args.yeni:
        shutil.rmtree(paths.CKPT_DIR / args.run, ignore_errors=True)
    trainer = build_sft_trainer(args.base, args.run, args.epochs, lr_scale=args.lr_scale, max_convs=args.en_fazla,
                                replay_rows=replay_rows, data_dir=args.veri)
    return trainer.run(parse_deadline(args.bitis))


if __name__ == "__main__":
    main()
