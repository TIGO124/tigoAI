"""Gece is kuyrugu: siradaki isi kaldigi yerden yurutur, bitis saatinde kaydedip durur.

Ornek:
    python -m tigoai.jobs --bitis 08:00
    python -m tigoai.jobs durum
"""
from __future__ import annotations

import argparse
import gc
import json
import time
import traceback
from datetime import datetime

import torch

from . import paths
from .train import build_pretrain_trainer, parse_deadline, parse_tokens
from .trainer import keep_awake

JOBS = [
    {"ad": "ab-adamw", "tur": "pretrain", "preset": "mini", "optim": "adamw", "tokens": "30M"},
    {"ad": "ab-muon", "tur": "pretrain", "preset": "mini", "optim": "muon", "tokens": "30M"},
    {"ad": "mini", "tur": "pretrain", "preset": "mini", "optim": "kazanan", "tokens": "300M"},
    {"ad": "mini-sohbet", "tur": "sft", "base": "mini", "epochs": 1},
    {"ad": "orta", "tur": "pretrain", "preset": "orta", "optim": "kazanan", "tokens": "6B", "tam_veri": True},
    {"ad": "orta-sohbet", "tur": "sft", "base": "orta"},
]
STATE = paths.LOG_DIR / "jobs.json"


def load_state() -> dict:
    if STATE.exists():
        return json.loads(STATE.read_text(encoding="utf-8"))
    return {"bitti": {}}


def save_state(state: dict) -> None:
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")


def model_meta(name: str) -> dict:
    p = paths.MODEL_DIR / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8"))["meta"] if p.exists() else {}


def winner(state: dict) -> str:
    a = state["bitti"].get("ab-adamw", {}).get("val_loss", float("inf"))
    m = state["bitti"].get("ab-muon", {}).get("val_loss", float("inf"))
    return "muon" if m <= a else "adamw"


def evaluate_prompts(name: str) -> None:
    from .engine import ChatEngine

    prompts = [l.strip() for l in open(paths.ROOT / "tests" / "eval_prompts.txt", encoding="utf-8")
               if l.strip() and not l.startswith("#")]
    eng = ChatEngine()
    out = paths.LOG_DIR / f"degerlendirme_{name}.txt"
    with open(out, "w", encoding="utf-8") as f:
        f.write(f"# {name} | {datetime.now():%Y-%m-%d %H:%M}\n")
        for p in prompts:
            f.write(f"\nS: {p}\nC: {eng.answer(p, name, temperature=0.7, max_new_tokens=160, seed=0)}\n")
    del eng
    print(f"Degerlendirme cevaplari: {out}", flush=True)


def refresh_sft_data(run: str) -> None:
    """Kimlik ornekleri (config/identity.jsonl) sonradan yazildiysa sohbet verisini yeniden kur.
    Baslamis bir SFT kosusunun verisi degistirilmez (devam bozulur)."""
    ident, train = paths.CONFIG_DIR / "identity.jsonl", paths.SFT_DIR / "train.jsonl"
    if (paths.CKPT_DIR / run / "latest.pt").exists():
        return
    if not train.exists() or (ident.exists() and ident.stat().st_mtime > train.stat().st_mtime):
        from .sft_data import build

        print("Sohbet verisi yeniden kuruluyor (kimlik ornekleri dahil)...", flush=True)
        build()


RESUME_WAIT_MAX = 3 * 3600  # devam eden kosu, suren veri hazirlamayi en fazla bu kadar bekler


def wait_running_prep(deadline) -> bool:
    """Devam eden kosu: veri hazirlama su an calisiyorsa bitmesini bekler; yeni veri bu baslangicta
    eklenir (gec eklenirse gorulen veri tekrar eder, gorulmeyen atlanir). Calismiyorsa beklemez."""
    from .data_prep import fineweb_tokens, lock_pid

    start = time.time()
    while lock_pid() is not None:
        if deadline and datetime.now() >= deadline:
            return False
        if time.time() - start > RESUME_WAIT_MAX:
            print("Veri hazirlama uzun surdu; eldeki veriyle devam (yeni veri sonraki baslangicta).", flush=True)
            break
        print(f"Veri hazirlama bitmek uzere ({fineweb_tokens() / 1e9:.2f}B token); yeni veri icin bekleniyor...",
              flush=True)
        time.sleep(120)
    return True


def wait_for_data(job: dict, deadline) -> bool:
    """Uzun on egitim ilk basladiginda veri penceresi donar; once butun veri hazir olmali.
    Veri hazirlama calisiyorsa bekler, calismiyorsa kaldigi yerden kendisi bitirir."""
    from .data_prep import DEFAULT_TOKENS, fineweb_tokens, is_complete, lock_pid, tokenize_with_restarts

    if (paths.CKPT_DIR / job["ad"] / "latest.pt").exists():
        return wait_running_prep(deadline)
    target, ran = parse_tokens(DEFAULT_TOKENS), False
    while not is_complete(target):
        if deadline and datetime.now() >= deadline:
            return False
        if lock_pid() is not None:
            print(f"Veri hazirlama suruyor ({fineweb_tokens() / 1e9:.2f}B / {target / 1e9:.1f}B), bekleniyor...",
                  flush=True)
            time.sleep(120)
            continue
        if ran:
            break
        print("Veri hazirlama tamamlanmamis; once o bitiriliyor (kaldigi yerden)...", flush=True)
        ran = True
        try:
            tokenize_with_restarts(DEFAULT_TOKENS)
        except SystemExit as e:
            print(f"Veri hazirlama hatasi: {e}", flush=True)
    have = fineweb_tokens()
    if not is_complete(target):
        if have < target // 2:
            raise RuntimeError(f"Veri yetersiz ({have / 1e9:.2f}B token). Ag/disk sorununu gider, "
                               "'python -m tigoai.data_prep tokenize' calistir.")
        print(f"UYARI: veri eksik ({have / 1e9:.2f}B token), eldekiyle devam ediliyor.", flush=True)
    return True


def data_ready() -> bool:
    """Veri hazirlama bitti mi: calismiyor ve hedefe ulasti (ya da butun dosyalar islendi)."""
    from .data_prep import DEFAULT_TOKENS, is_complete, lock_pid

    return lock_pid() is None and is_complete(parse_tokens(DEFAULT_TOKENS))


def run_job(job: dict, state: dict, deadline) -> str:
    if job["tur"] == "pretrain":
        if job.get("tam_veri") and not wait_for_data(job, deadline):
            return "durdu"
        optim = winner(state) if job["optim"] == "kazanan" else job["optim"]
        # Devam eden uzun kosu, veri hazirlama tamamen bitince yeni veriyi bir kez ekler (yarim veriyle degil).
        grow = bool(job.get("tam_veri")) and data_ready()
        if job.get("tam_veri") and not grow:
            print("Veri hazirlama bitmemis; yeni veri bittigi gece eklenecek, bu gece eldekiyle devam.", flush=True)
        trainer = build_pretrain_trainer(job["preset"], job["ad"], optim, parse_tokens(job["tokens"]),
                                         grow_data=grow)
    else:
        from .sft import build_sft_trainer

        refresh_sft_data(job["ad"])
        trainer = build_sft_trainer(str(paths.MODEL_DIR / f"{job['base']}.pt"), job["ad"], job.get("epochs", 2))
    result = trainer.run(deadline)
    del trainer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if result == "bitti" and job["tur"] == "sft":
        evaluate_prompts(job["ad"])
    return result


def status() -> None:
    state = load_state()
    print("Is kuyrugu:")
    for job in JOBS:
        done = state["bitti"].get(job["ad"])
        if done:
            ev = f"val_loss={done['val_loss']:.4f}" if "val_loss" in done else ""
            print(f"  [bitti]  {job['ad']} {ev}")
            continue
        log = paths.LOG_DIR / f"{job['ad']}.jsonl"
        last = None
        if log.exists():
            for line in open(log, encoding="utf-8"):
                rec = json.loads(line)
                if "loss" in rec:
                    last = rec
        print(f"  [sirada] {job['ad']}" + (f" (son: {last['token'] / 1e9:.2f}B token, loss {last['loss']:.3f})"
                                           if last else ""))
    summary = paths.LOG_DIR / "gece_ozeti.txt"
    if summary.exists():
        print("\nSon geceler:")
        for line in open(summary, encoding="utf-8").readlines()[-5:]:
            print("  " + line.rstrip())


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="TigoAI gece is kuyrugu")
    ap.add_argument("komut", nargs="?", default="calistir", choices=["calistir", "durum"])
    ap.add_argument("--bitis", help="bu saatte kaydedip dur, or. 08:00")
    args = ap.parse_args(argv)
    if args.komut == "durum":
        return status()
    try:
        deadline = parse_deadline(args.bitis)
    except ValueError as e:  # gece yazim hatasi yuzunden bosa gitmesin
        print(f"{e}; 08:00 kullaniliyor.", flush=True)
        deadline = parse_deadline("08:00")
    state = load_state()
    print(f"TigoAI gece kuyrugu basladi {datetime.now():%H:%M}"
          + (f", bitis {deadline:%Y-%m-%d %H:%M}" if deadline else ""), flush=True)
    for job in JOBS:
        if job["ad"] in state["bitti"]:
            continue
        if deadline and datetime.now() >= deadline:
            break
        print(f"\n===== {job['ad']} =====", flush=True)
        keep_awake(True)  # veri kurma/bekleme sirasinda da uyumasin (egitim bitince kendisi kapatir)
        try:
            result = run_job(job, state, deadline)
        except Exception:
            err = traceback.format_exc()
            paths.LOG_DIR.mkdir(parents=True, exist_ok=True)
            with open(paths.LOG_DIR / "hata.log", "a", encoding="utf-8") as f:
                f.write(f"\n[{datetime.now():%Y-%m-%d %H:%M}] {job['ad']}\n{err}")
            print(f"{err}\nHATA: {job['ad']} durdu, ayrinti logs/hata.log", flush=True)
            raise SystemExit(1)
        if result != "bitti":
            break
        state["bitti"][job["ad"]] = {"zaman": datetime.now().isoformat(timespec="seconds"), **model_meta(job["ad"])}
        save_state(state)
    else:
        print("Tum isler bitti. TigoAI hazir: Sohbet.bat", flush=True)
    keep_awake(False)
    status()


if __name__ == "__main__":
    main()
