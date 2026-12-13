"""On egitim komutu.

Ornek:
    python -m tigoai.train --preset mini --run mini --optim muon --tokens 400M --bitis 08:00
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from datetime import datetime, timedelta

import torch

from . import paths
from .dataset import PretrainData, PretrainEval, make_sampler
from .model import ModelConfig
from .tokenizer import TigoTokenizer
from .trainer import RunConfig, Trainer, default_compile


def parse_tokens(text: str) -> int:
    text = text.strip().upper().replace("_", "")
    mult = {"K": 1e3, "M": 1e6, "B": 1e9}.get(text[-1:], None)
    return int(float(text[:-1]) * mult) if mult else int(float(text))


def parse_deadline(text: str | None) -> datetime | None:
    """'08:00', '8.30' ya da '7' -> bir sonraki o saat (gecmisse yarin)."""
    if not text:
        return None
    m = re.fullmatch(r"\s*(\d{1,2})(?:[:.](\d{2}))?\s*", text)
    if not m or int(m.group(1)) > 23 or int(m.group(2) or 0) > 59:
        raise ValueError(f"Saat anlasilmadi: {text!r} (ornek 08:00)")
    hour, minute = int(m.group(1)), int(m.group(2) or 0)
    now = datetime.now()
    deadline = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if deadline <= now:
        deadline += timedelta(days=1)
    return deadline


def committed_tokens() -> dict[str, int]:
    """Veri hazirlamanin tamamladigi token sayisi (dosya basina). Yarim kalan ekler okunmaz."""
    p = paths.PRETRAIN_DIR / "progress.json"
    if not p.exists():
        return {}
    return {k: v // 2 for k, v in json.loads(p.read_text(encoding="utf-8")).get("sizes", {}).items()}


def pretrain_sources() -> list[tuple]:
    done = committed_tokens()
    sources = []
    for name, repeat in (("fineweb.bin", 1), ("wiki.bin", 2)):  # Vikipedi iki tur
        if done.get(name, 0) > 0:
            sources.append((paths.PRETRAIN_DIR / name, repeat, done[name]))
    if not any(s[0].name == "fineweb.bin" for s in sources):
        raise SystemExit("Veri yok: data/pretrain/fineweb.bin. Once 'python -m tigoai.data_prep tokenize' calistir.")
    return sources


def build_pretrain_trainer(preset: str, run: str, optim: str, tokens: int, compile_: bool | None = None,
                           micro_batch: int | None = None, echo: bool = True, grow_data: bool = False) -> Trainer:
    """grow_data: devam eden kosu sonradan hazirlanan veriyi de kullansin (pencereler bir kez genisler)."""
    presets = paths.load_presets()
    pm = paths.model_preset(preset)
    tok = TigoTokenizer(paths.TOKENIZER_PATH)
    mcfg = ModelConfig(vocab_size=tok.vocab_size, **pm["model"])
    sched = presets["schedule"]
    rc = RunConfig(
        run=run, kind="pretrain", preset=preset, optim=optim, target_tokens=tokens,
        micro_batch=micro_batch or pm["train"]["micro_batch"], tokens_per_step=pm["train"]["tokens_per_step"],
        seq_len=mcfg.seq_len, warmup_frac=sched["warmup_frac"], min_warmup_steps=sched["min_warmup_steps"],
        decay_frac=sched["decay_frac"], final_lr_frac=sched["final_lr_frac"],
        compile=default_compile() if compile_ is None else compile_,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    prior = paths.CKPT_DIR / run / "run.json"
    limits = json.loads(prior.read_text(encoding="utf-8")).get("data_windows") if prior.exists() else None
    data = PretrainData(pretrain_sources(), mcfg.seq_len, rc.micro_batch, rc.grad_accum, rc.seed, device, limits,
                        grow=grow_data)
    rc.data_windows = list(data.n_windows)
    evaluator = PretrainEval(paths.PRETRAIN_DIR / "val.bin", mcfg.seq_len, 256, rc.micro_batch, tok, device,
                             max_tokens=committed_tokens().get("val.bin", 0))
    return Trainer(rc, mcfg, data, presets["optim"][optim], evaluator, make_sampler(tok), device, echo=echo)


def main(argv: list[str] | None = None) -> str:
    ap = argparse.ArgumentParser(description="TigoAI on egitim")
    ap.add_argument("--preset", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--optim", default="muon", choices=["muon", "adamw"])
    ap.add_argument("--tokens", required=True, help="hedef token, or. 400M veya 3B")
    ap.add_argument("--bitis", help="bu saatte kaydedip dur, or. 08:00")
    ap.add_argument("--derlemesiz", action="store_true", help="torch.compile kullanma (yavas, hata ayiklama icin)")
    ap.add_argument("--micro-batch", type=int)
    ap.add_argument("--yeni", action="store_true", help="eski checkpoint'i silip sifirdan basla")
    args = ap.parse_args(argv)
    if args.yeni:
        shutil.rmtree(paths.CKPT_DIR / args.run, ignore_errors=True)
    trainer = build_pretrain_trainer(args.preset, args.run, args.optim, parse_tokens(args.tokens),
                                     False if args.derlemesiz else None, args.micro_batch)
    return trainer.run(parse_deadline(args.bitis))


if __name__ == "__main__":
    main()
