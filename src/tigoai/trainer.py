"""Ortak egitim dongusu (on egitim ve SFT).

Gece calismasi icin: belirli saatte durur, 20 dakikada bir atomik checkpoint alir,
kaldigi yerden tam devam eder, calisirken bilgisayarin uyumasini engeller.
"""
from __future__ import annotations

import contextlib
import ctypes
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Protocol

import torch

from . import paths
from .model import GPT, ModelConfig, load_model_file, save_model_file

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")  # Triton 3.9 uyarisini sustur, eski davranis
from .optim import build_optimizers, lr_multiplier, set_lr


@dataclass
class RunConfig:
    run: str
    kind: str  # "pretrain" | "sft"
    preset: str
    optim: str  # "muon" | "adamw"
    target_tokens: int
    micro_batch: int
    tokens_per_step: int
    seq_len: int
    warmup_frac: float = 0.02
    min_warmup_steps: int = 50
    decay_frac: float = 0.2
    final_lr_frac: float = 0.0
    lr_scale: float = 1.0
    log_every: int = 10
    eval_every: int = 250
    sample_every: int = 500
    ckpt_minutes: float = 20.0
    seed: int = 1337
    compile: bool = False
    init_from: str | None = None
    data_windows: list | None = None  # on egitim: kaynak basina pencere sayisi (devamda sabit, istenirse buyur)

    @property
    def grad_accum(self) -> int:
        return max(1, self.tokens_per_step // (self.micro_batch * self.seq_len))

    @property
    def step_tokens(self) -> int:
        return self.grad_accum * self.micro_batch * self.seq_len

    @property
    def total_steps(self) -> int:
        return max(1, math.ceil(self.target_tokens / self.step_tokens))

    @property
    def warmup_steps(self) -> int:
        return min(self.total_steps, max(self.min_warmup_steps, round(self.warmup_frac * self.total_steps)))


class DataProvider(Protocol):
    def batch(self, step: int, micro: int) -> tuple[torch.Tensor, torch.Tensor, int]: ...


def keep_awake(on: bool) -> None:
    """Windows: calisirken uykuyu engeller (sistem ayari degistirmez, surec bitince kalkar)."""
    if sys.platform != "win32":
        return
    flags = 0x80000000 | (0x00000001 if on else 0)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    with contextlib.suppress(Exception):
        ctypes.windll.kernel32.SetThreadExecutionState(flags)


def limit_vram(margin_gb: float = 0.6) -> None:
    """Windows surucusu VRAM dolunca sessizce sistem RAM'ine tasar (cok yavaslar). Bunun yerine
    bos VRAM asilinca PyTorch OOM versin; egitim micro-batch'i kucultup devam eder."""
    free, total = torch.cuda.mem_get_info()
    frac = (free + torch.cuda.memory_reserved() - margin_gb * 1e9) / total
    torch.cuda.set_per_process_memory_fraction(min(0.95, max(0.3, frac)))


def default_compile() -> bool:
    """torch.compile bu GPU'da ~2.3x hizli (bench); CUDA yoksa ya da TIGOAI_COMPILE=0 ise kapali."""
    return torch.cuda.is_available() and os.environ.get("TIGOAI_COMPILE", "1") != "0"


def fmt_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, m = divmod(seconds // 60, 60)
    return f"{h}sa {m:02d}dk"


class Trainer:
    def __init__(
        self,
        rc: RunConfig,
        mcfg: ModelConfig,
        data: DataProvider,
        optim_cfg: dict,
        evaluator: Callable[[GPT], dict] | None = None,
        sampler: Callable[[GPT], str] | None = None,
        device: str | None = None,
        ckpt_root: Path | None = None,
        log_dir: Path | None = None,
        echo: bool = True,
    ):
        self.rc, self.mcfg, self.data = rc, mcfg, data
        self.evaluator, self.sampler, self.echo = evaluator, sampler, echo
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.run_dir = (ckpt_root or paths.CKPT_DIR) / rc.run
        self.log_dir = log_dir or paths.LOG_DIR
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        if self.device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            limit_vram()
        torch.manual_seed(rc.seed)
        self.model = GPT(mcfg).to(self.device)
        scaled = {k: (v * rc.lr_scale if k.endswith("lr") else v) for k, v in optim_cfg.items()}
        self.opts = build_optimizers(self.model, rc.optim, scaled)
        self.step, self.tokens, self.train_seconds = 0, 0, 0.0
        self.last_eval: dict = {}
        self.best_val = float("inf")
        if not self._try_resume() and rc.init_from:
            init = load_model_file(rc.init_from, device=self.device, dtype=torch.float32)
            self.model.load_state_dict(init.state_dict())
            self._log_line(f"Baslangic agirliklari: {rc.init_from}")
        self.fwd = torch.compile(self.model) if rc.compile else self.model

    # ---------------------------------------------------------------- yardimcilar
    def _autocast(self):
        if self.device == "cuda":
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    def _log_line(self, text: str) -> None:
        if self.echo:
            print(text, flush=True)

    def _log_json(self, record: dict) -> None:
        record = {"zaman": datetime.now().isoformat(timespec="seconds"), "run": self.rc.run, **record}
        with open(self.log_dir / f"{self.rc.run}.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    # ---------------------------------------------------------------- checkpoint
    def save_checkpoint(self) -> None:
        state = {
            "model": self.model.state_dict(),
            "optims": [o.state_dict() for o in self.opts],
            "step": self.step,
            "tokens": self.tokens,
            "train_seconds": self.train_seconds,
            "best_val": self.best_val,
            "last_eval": self.last_eval,
            "run_config": asdict(self.rc),
            "model_config": self.mcfg.to_dict(),
        }
        latest, prev = self.run_dir / "latest.pt", self.run_dir / "prev.pt"
        tmp = self.run_dir / "latest.tmp"
        torch.save(state, tmp)
        if latest.exists():
            os.replace(latest, prev)
        os.replace(tmp, latest)
        (self.run_dir / "run.json").write_text(json.dumps(asdict(self.rc), indent=1), encoding="utf-8")

    def _try_resume(self) -> bool:
        latest = self.run_dir / "latest.pt"
        if not latest.exists():
            return False
        try:
            state = torch.load(latest, map_location=self.device, weights_only=True)
        except Exception as e:  # bozuk dosya: bir onceki checkpoint'e don
            prev = self.run_dir / "prev.pt"
            self._log_line(f"latest.pt okunamadi ({e}); prev.pt deneniyor")
            state = torch.load(prev, map_location=self.device, weights_only=True)
        old = state["run_config"]
        for key in ("preset", "optim", "kind", "tokens_per_step", "seq_len"):  # micro-batch serbest
            if old[key] != getattr(self.rc, key):
                raise SystemExit(f"Devam edilemez: '{key}' degismis ({old[key]} -> {getattr(self.rc, key)})."
                                 " Yeni baslatmak icin --yeni kullan.")
        if self.rc.target_tokens != old["target_tokens"]:
            old_total = math.ceil(old["target_tokens"] / self.rc.step_tokens)
            if state["step"] >= int(old_total * (1 - self.rc.decay_frac)):
                raise SystemExit("Hedef token degistirilemez: ogrenme hizi dususu baslamis.")
            self._log_line(f"Hedef token guncellendi: {old['target_tokens']:,} -> {self.rc.target_tokens:,}")
            self._log_json({"olay": "hedef_guncellendi", "adim": state["step"], "eski": old["target_tokens"],
                            "yeni": self.rc.target_tokens})
        old_win, new_win = old.get("data_windows"), self.rc.data_windows
        if old_win and new_win and list(old_win) != list(new_win):
            self._log_line(f"Veri genisletildi: pencereler {old_win} -> {new_win} (karistirma yenilendi)")
            self._log_json({"olay": "veri_genisledi", "adim": state["step"], "eski": old_win, "yeni": new_win})
        self.model.load_state_dict(state["model"])
        for opt, sd in zip(self.opts, state["optims"]):
            opt.load_state_dict(sd)
        self.step, self.tokens = state["step"], state["tokens"]
        self.train_seconds = state.get("train_seconds", 0.0)
        self.best_val = state.get("best_val", float("inf"))
        self.last_eval = state.get("last_eval", {})
        self._log_line(f"Devam ediliyor: adim {self.step}/{self.rc.total_steps}, {self.tokens:,} token")
        return True

    # ---------------------------------------------------------------- egitim
    def train_step(self) -> tuple[float, float]:
        while True:
            try:
                return self._train_step()
            except torch.cuda.OutOfMemoryError:
                if self.rc.micro_batch < 2 or self.rc.micro_batch % 2:
                    raise
            self._shrink_micro_batch()  # hata nesnesi (ve tuttugu tensorler) birakildiktan sonra

    def _shrink_micro_batch(self) -> None:
        """VRAM yetmezse micro-batch'i yariya indir. Adim basina satirlar ayni kalir:
        satir = (adim * birikim + parca) * micro, birikim iki katina cikar."""
        for opt in self.opts:
            opt.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        old = self.rc.micro_batch
        self.rc.micro_batch = old // 2
        if hasattr(self.data, "micro_batch"):
            self.data.micro_batch, self.data.grad_accum = self.rc.micro_batch, self.rc.grad_accum
        self._log_line(f"VRAM yetmedi: micro-batch {old} -> {self.rc.micro_batch} (adim basina veri ayni)")

    def _train_step(self) -> tuple[float, float]:
        rc = self.rc
        set_lr(self.opts, lr_multiplier(self.step, rc.total_steps, rc.warmup_steps, rc.decay_frac, rc.final_lr_frac))
        batches = [self.data.batch(self.step, m) for m in range(rc.grad_accum)]
        n_valid = max(1, sum(n for _, _, n in batches))
        loss_acc = torch.zeros((), device=self.device)
        for x, y, _ in batches:
            with self._autocast():
                loss = self.fwd(x, y, reduction="sum") / n_valid
            loss.backward()
            loss_acc += loss.detach()
        gnorm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        for opt in self.opts:
            opt.step()
        for opt in self.opts:
            opt.zero_grad(set_to_none=True)
        self.step += 1
        self.tokens += rc.step_tokens
        return float(loss_acc), float(gnorm)

    def evaluate(self) -> dict:
        if self.evaluator is None:
            return {}
        self.model.eval()
        with torch.no_grad(), self._autocast():
            result = self.evaluator(self.model)
        self.model.train()
        self.last_eval = result
        if "val_loss" in result:
            self.best_val = min(self.best_val, result["val_loss"])
        return result

    def write_samples(self) -> None:
        if self.sampler is None:
            return
        self.model.eval()
        with torch.no_grad(), self._autocast():
            text = self.sampler(self.model)
        self.model.train()
        with open(self.log_dir / f"{self.rc.run}_ornekler.txt", "a", encoding="utf-8") as f:
            f.write(f"\n===== adim {self.step} | {self.tokens:,} token | {datetime.now():%Y-%m-%d %H:%M} =====\n")
            f.write(text + "\n")

    def export(self) -> Path:
        out = paths.MODEL_DIR / f"{self.rc.run}.pt"
        meta = {
            "run": self.rc.run, "kind": self.rc.kind, "preset": self.rc.preset, "optim": self.rc.optim,
            "params": self.model.n_params(), "tokens": self.tokens, "base": self.rc.init_from,
            "tarih": datetime.now().isoformat(timespec="seconds"), **self.last_eval,
        }
        save_model_file(self.model, out, meta)
        return out

    def run(self, deadline: datetime | None = None) -> str:
        """'bitti' (hedefe ulasti) veya 'durdu' (saat/DUR dosyasi/Ctrl+C) dondurur."""
        rc = self.rc
        stop_file = self.log_dir / "DUR"
        self.model.train()
        keep_awake(True)
        start_step, start_tokens, t_session = self.step, self.tokens, time.time()
        t_ckpt = t_log = time.time()
        log_tokens = self.tokens
        reason = "bitti"
        self._log_line(
            f"[{rc.run}] {self.model.n_params() / 1e6:.1f}M parametre | {rc.optim} | "
            f"adim {self.step}/{rc.total_steps} | {rc.grad_accum}x{rc.micro_batch}x{rc.seq_len} token/adim"
            + (f" | bitis {deadline:%H:%M}" if deadline else "")
        )
        try:
            while self.step < rc.total_steps:
                if deadline and datetime.now() >= deadline:
                    reason = "durdu"
                    break
                if stop_file.exists():
                    stop_file.unlink(missing_ok=True)
                    reason = "durdu"
                    break
                t0 = time.time()
                loss, gnorm = self.train_step()
                self.train_seconds += time.time() - t0
                if not math.isfinite(loss):
                    self.save_checkpoint()
                    raise SystemExit(f"Kayip sonsuz/NaN oldu (adim {self.step}). Ogrenme hizini dusurmek gerekebilir.")
                if self.step % rc.log_every == 0 or self.step == rc.total_steps:
                    now = time.time()
                    tps = (self.tokens - log_tokens) / max(1e-6, now - t_log)
                    t_log, log_tokens = now, self.tokens
                    left = self._eta_seconds(tps)
                    self._log_line(
                        f"adim {self.step}/{rc.total_steps} | loss {loss:.4f} | gnorm {gnorm:.2f} | "
                        f"{tps / 1000:.1f}k tok/sn | %{100 * self.step / rc.total_steps:.1f} | kalan ~{fmt_duration(left)}"
                    )
                    self._log_json({"adim": self.step, "token": self.tokens, "loss": loss, "gnorm": gnorm, "tok_sn": tps})
                if self.step % rc.eval_every == 0:
                    ev = self.evaluate()
                    if ev:
                        self._log_line("  degerlendirme: " + ", ".join(f"{k}={v:.4f}" for k, v in ev.items()))
                        self._log_json({"adim": self.step, "token": self.tokens, **ev})
                if self.step % rc.sample_every == 0:
                    self.write_samples()
                if time.time() - t_ckpt >= rc.ckpt_minutes * 60:
                    self.save_checkpoint()
                    t_ckpt = time.time()
        except KeyboardInterrupt:
            reason = "durdu"
            self._log_line("Ctrl+C: kaydedilip cikiliyor...")
        finally:
            keep_awake(False)
        if self.step >= rc.total_steps:
            reason = "bitti"
            ev = self.evaluate()
            if ev:
                self._log_json({"adim": self.step, "token": self.tokens, "son": True, **ev})
            self.write_samples()
        self.save_checkpoint()
        if reason == "bitti":
            out = self.export()
            self._log_line(f"Egitim bitti. Model: {out}")
        self._write_summary(reason, start_step, start_tokens, time.time() - t_session)
        return reason

    def _eta_seconds(self, fallback_tps: float) -> float:
        """Kalan egitim suresi, tum kosunun ortalama hiziyla. Anlik ya da tek oturumun hizi yaniltir
        (derleme, acik oyun). Adim satiri ve gece ozeti bunu kullanir, ikisi ayni sureyi gosterir."""
        tps = self.tokens / self.train_seconds if self.train_seconds > 0 else fallback_tps
        return (self.rc.total_steps - self.step) * self.rc.step_tokens / max(tps, 1)

    def _write_summary(self, reason: str, start_step: int, start_tokens: int, seconds: float) -> None:
        rc = self.rc
        done = self.tokens - start_tokens
        left_s = self._eta_seconds(done / max(1.0, seconds))
        ev = ", ".join(f"{k}={v:.4f}" for k, v in self.last_eval.items()) or "-"
        line = (
            f"{datetime.now():%Y-%m-%d %H:%M} | {rc.run} | {reason} | bu oturum {self.step - start_step} adim, "
            f"{done / 1e6:.0f}M token, {fmt_duration(seconds)} | toplam %{100 * self.step / rc.total_steps:.1f} "
            f"({self.tokens / 1e9:.2f}B token) | {ev} | kalan ~{fmt_duration(left_s)} GPU"
        )
        with open(self.log_dir / "gece_ozeti.txt", "a", encoding="utf-8") as f:
            f.write(line + "\n")
        self._log_line(line)
