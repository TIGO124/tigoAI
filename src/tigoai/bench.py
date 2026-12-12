"""Hiz olcumu: preset ve micro-batch basina token/sn, VRAM ve MFU.

Ornek: python -m tigoai.bench --presets mini orta --micro 8 16
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from datetime import datetime

import torch

from . import paths
from .model import GPT, ModelConfig
from .optim import build_optimizers
from .trainer import limit_vram

PEAK_TFLOPS = 25.5  # RTX 3060, bf16 (fp32 biriktirme), yogun


def bench_one(preset: str, micro: int, optim: str = "muon", compile_: bool = False, steps: int = 3) -> dict:
    pm = paths.model_preset(preset)
    cfg = ModelConfig(vocab_size=32768, **pm["model"])
    accum = max(1, pm["train"]["tokens_per_step"] // (micro * cfg.seq_len))
    model = GPT(cfg).cuda()
    opts = build_optimizers(model, optim, paths.load_presets()["optim"][optim])
    fwd = torch.compile(model) if compile_ else model
    x = torch.randint(0, cfg.vocab_size, (micro, cfg.seq_len + 1), device="cuda")

    def one_step():
        for _ in range(accum):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = fwd(x[:, :-1], x[:, 1:])
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for o in opts:
            o.step()
        for o in opts:
            o.zero_grad(set_to_none=True)

    torch.cuda.reset_peak_memory_stats()
    one_step()  # isinma (ve derleme)
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(steps):
        one_step()
    torch.cuda.synchronize()
    dt = time.time() - t
    tps = steps * accum * micro * cfg.seq_len / dt
    return {
        "preset": preset, "micro_batch": micro, "accum": accum, "optim": optim, "compile": compile_,
        "params_M": round(model.n_params() / 1e6, 1), "tok_sn": round(tps),
        "vram_GB": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "mfu": round(tps * model.flops_per_token() / (PEAK_TFLOPS * 1e12), 3),
        "sn_per_adim": round(dt / steps, 2),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="TigoAI hiz olcumu")
    ap.add_argument("--presets", nargs="+", default=["mini", "orta"])
    ap.add_argument("--micro", nargs="+", type=int, default=[8, 16, 32])
    ap.add_argument("--optim", default="muon")
    ap.add_argument("--mod", default="derlemeli", choices=["derlemeli", "derlemesiz", "ikisi"])
    ap.add_argument("--adim", type=int, default=3)
    args = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU bulunamadi.")
    torch.backends.cuda.matmul.allow_tf32 = True
    limit_vram()  # tasarsa sistem RAM'ine dusup yanlis olcmesin, OOM versin
    print(f"GPU: {torch.cuda.get_device_name(0)} | torch {torch.__version__}")
    results = []
    modes = {"derlemeli": [True], "derlemesiz": [False], "ikisi": [False, True]}[args.mod]
    for preset in args.presets:
        for micro in args.micro:
            for comp in modes:
                try:
                    r = bench_one(preset, micro, args.optim, comp, args.adim)
                except torch.cuda.OutOfMemoryError:
                    r = {"preset": preset, "micro_batch": micro, "compile": comp, "hata": "VRAM yetmedi"}
                except Exception as e:  # derleme hatasi vb.
                    r = {"preset": preset, "micro_batch": micro, "compile": comp, "hata": str(e)[:200]}
                results.append(r)
                print(json.dumps(r, ensure_ascii=False), flush=True)
                gc.collect()
                torch.cuda.empty_cache()
    paths.LOG_DIR.mkdir(parents=True, exist_ok=True)
    out = paths.LOG_DIR / "bench.json"
    out.write_text(json.dumps({"tarih": datetime.now().isoformat(timespec="seconds"),
                               "gpu": torch.cuda.get_device_name(0), "sonuclar": results},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Kaydedildi: {out}")


if __name__ == "__main__":
    main()
