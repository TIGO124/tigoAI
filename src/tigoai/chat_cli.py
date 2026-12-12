"""Terminalden (cmd) sohbet.

Ornek: python -m tigoai.chat_cli --model mini-sohbet
Komutlar: /yeni, /model, /model 2, /sicaklik 0.8, /yardim, /cik
Cevap yazilirken Ctrl+C cevabi durdurur; bos satirda Ctrl+C cikar.
"""
from __future__ import annotations

import argparse
from typing import Callable

from .engine import ChatEngine

HELP = ("/yeni: yeni sohbet | /model: modelleri listele | /model 2 ya da /model ad: model degistir | "
        "/sicaklik 0.8: yaraticilik (0.1-1.5) | /cik: cikis")


def describe(m: dict) -> str:
    kind = "sohbet" if m["sohbet"] else "ham (sohbet etmez, metni devam ettirir)"
    return f"{m['ad']} - {m['parametre_M']}M parametre, {kind}"


def pick(models: list[dict], arg: str) -> str | None:
    """'/model' argumanini (sira numarasi ya da ad) model adina cevirir."""
    if arg.isdigit() and 1 <= int(arg) <= len(models):
        return models[int(arg) - 1]["ad"]
    return arg if any(m["ad"] == arg for m in models) else None


def main(argv: list[str] | None = None, engine: ChatEngine | None = None,
         read: Callable[[str], str] = input) -> None:
    ap = argparse.ArgumentParser(description="TigoAI terminal sohbeti")
    ap.add_argument("--model", help="models/ icindeki ad (bos: en yeni sohbet modeli)")
    ap.add_argument("--sicaklik", type=float, default=0.7)
    ap.add_argument("--max-token", type=int, default=300)
    args = ap.parse_args(argv)
    eng = engine or ChatEngine()
    models = eng.list_models()
    if not models:
        print("Henuz egitilmis model yok. Once Gece.bat ile egitim gerekli; ilk model sabah hazir olur.")
        return
    name = pick(models, args.model) if args.model else models[0]["ad"]
    if name is None:
        print(f"Model bulunamadi: {args.model}")
        name = models[0]["ad"]
    temp = args.sicaklik
    print(f"TigoAI | model: {describe(next(m for m in models if m['ad'] == name))} | {eng.device}")
    print(HELP)
    history: list[dict] = []
    while True:
        try:
            text = read("\nSen: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        cmd, _, arg = text.partition(" ")
        if cmd == "/cik":
            break
        if cmd == "/yardim":
            print(HELP)
            continue
        if cmd == "/yeni":
            history = []
            print("(yeni sohbet)")
            continue
        if cmd == "/model":
            models = eng.list_models()
            chosen = pick(models, arg.strip()) if arg.strip() else None
            if chosen:
                name, history = chosen, []
                print(f"(model: {name}, yeni sohbet)")
            else:
                for i, m in enumerate(models, 1):
                    print(f"  {i}. {describe(m)}" + ("  <- secili" if m["ad"] == name else ""))
            continue
        if cmd == "/sicaklik":
            try:
                temp = min(1.5, max(0.1, float(arg.replace(",", "."))))
                print(f"(sicaklik {temp})")
            except ValueError:
                print("Ornek: /sicaklik 0.8")
            continue
        if not text:
            continue
        history.append({"role": "user", "content": text})
        print("TigoAI: ", end="", flush=True)
        reply = ""
        try:
            for piece in eng.stream(history, name, temperature=temp, max_new_tokens=args.max_token):
                reply += piece
                print(piece, end="", flush=True)
        except KeyboardInterrupt:
            print(" [durduruldu]", end="")
        print()
        history.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()
