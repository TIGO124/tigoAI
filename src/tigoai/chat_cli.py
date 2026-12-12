"""Terminalden hizli sohbet.

Ornek: python -m tigoai.chat_cli --model mini-sohbet
Komutlar: /yeni (gecmisi sil), /cik
"""
from __future__ import annotations

import argparse

from .engine import ChatEngine


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="TigoAI terminal sohbeti")
    ap.add_argument("--model", help="models/ icindeki ad (bos: ilk sohbet modeli)")
    ap.add_argument("--sicaklik", type=float, default=0.7)
    ap.add_argument("--max-token", type=int, default=300)
    args = ap.parse_args(argv)
    eng = ChatEngine()
    models = eng.list_models()
    if not models:
        raise SystemExit("models/ klasorunde model yok. Once egitim gerekli (Gece.bat).")
    name = args.model or models[0]["ad"]
    print(f"TigoAI ({name}, {eng.device}) | /yeni: yeni sohbet, /cik: cikis")
    history: list[dict] = []
    while True:
        try:
            text = input("\nSen: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text == "/cik":
            break
        if text == "/yeni":
            history = []
            print("(yeni sohbet)")
            continue
        if not text:
            continue
        history.append({"role": "user", "content": text})
        print("TigoAI: ", end="", flush=True)
        reply = ""
        try:
            for piece in eng.stream(history, name, temperature=args.sicaklik, max_new_tokens=args.max_token):
                reply += piece
                print(piece, end="", flush=True)
        except KeyboardInterrupt:
            print(" [durduruldu]", end="")
        print()
        history.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()
