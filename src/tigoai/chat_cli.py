"""Terminalden (cmd) sade sohbet.

Ornek: python -m tigoai.chat_cli --model mini-sohbet
Komutlar: /yeni, /model, /model 2, /sicaklik 0.8, /yardim, /cik
Cevap yazilirken Ctrl+C cevabi durdurur; bos satirda Ctrl+C cikar.
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Callable

from .engine import ChatEngine

HELP = [
    ("/yeni", "yeni sohbet"),
    ("/model", "modelleri listele, /model 2 ile değiştir"),
    ("/sicaklik 0.8", "yaratıcılık, 0,1 ile 1,5 arası"),
    ("/cik", "çıkış"),
    ("Ctrl+C", "yazılan cevabı durdurur"),
]
ALIASES = {"/yardım": "/yardim", "/?": "/yardim", "/çık": "/cik", "/çik": "/cik", "/q": "/cik", "/sıcaklık": "/sicaklik"}


class Style:
    """ANSI renkleri; sadece gercek terminalde ve NO_COLOR yoksa."""

    def __init__(self, on: bool):
        self.on = on

    def _wrap(self, code: str, text: str) -> str:
        return f"\x1b[{code}m{text}\x1b[0m" if self.on else text

    def dim(self, text: str) -> str:
        return self._wrap("2", text)

    def bold(self, text: str) -> str:
        return self._wrap("1", text)

    def accent(self, text: str) -> str:
        return self._wrap("38;2;94;186;176", text)  # web arayuzundeki teal


def color_ok(stream) -> bool:
    if os.environ.get("NO_COLOR") or not getattr(stream, "isatty", lambda: False)():
        return False
    if os.name != "nt":
        return True
    try:  # cmd: ANSI icin sanal terminal modunu ac
        import ctypes

        k32 = ctypes.windll.kernel32
        handle, mode = k32.GetStdHandle(-11), ctypes.c_uint32()
        return bool(k32.GetConsoleMode(handle, ctypes.byref(mode)) and k32.SetConsoleMode(handle, mode.value | 0x0004))
    except Exception:
        return False


def num(x: float) -> str:
    return f"{x:g}".replace(".", ",")


def describe(m: dict) -> str:
    return f"{m['ad']}  {num(m['parametre_M'])}M  {'sohbet' if m['sohbet'] else 'ham'}"


def pick(models: list[dict], arg: str) -> str | None:
    """'/model' argumanini (sira numarasi ya da ad) model adina cevirir."""
    if arg.isdigit() and 1 <= int(arg) <= len(models):
        return models[int(arg) - 1]["ad"]
    return arg if any(m["ad"] == arg for m in models) else None


def model_table(models: list[dict], current: str, st: Style) -> str:
    width = max(len(m["ad"]) for m in models)
    rows = []
    for i, m in enumerate(models, 1):
        kind = "sohbet" if m["sohbet"] else "ham"
        row = f"  {i}  {m['ad']:<{width}}  {num(m['parametre_M']):>5}M  {kind}"
        rows.append(row + (st.accent("  seçili") if m["ad"] == current else ""))
    return "\n".join(rows)


def main(argv: list[str] | None = None, engine: ChatEngine | None = None,
         read: Callable[[str], str] = input) -> None:
    ap = argparse.ArgumentParser(description="TigoAI terminal sohbeti")
    ap.add_argument("--model", help="models/ icindeki ad (bos: en yeni sohbet modeli)")
    ap.add_argument("--sicaklik", type=float, default=0.7)
    ap.add_argument("--max-token", type=int, default=300)
    args = ap.parse_args(argv)
    st = Style(color_ok(sys.stdout))
    eng = engine or ChatEngine()
    models = eng.list_models()
    if not models:
        print("Henüz eğitilmiş model yok. Önce Gece.bat ile eğitim gerekli; ilk model sabah hazır olur.")
        return
    name = pick(models, args.model) if args.model else models[0]["ad"]
    if name is None:
        print(f"Model bulunamadı: {args.model}")
        name = models[0]["ad"]
    temp = args.sicaklik
    info = next(m for m in models if m["ad"] == name)
    print(f"{st.bold('TigoAI')}  {st.dim(describe(info) + '  ' + ('GPU' if eng.device == 'cuda' else 'CPU'))}")
    print(st.dim("Komutlar için /yardim. Cevap yazılırken Ctrl+C durdurur."))
    history: list[dict] = []

    def note(text: str) -> None:
        print(st.dim(f"  {text}"))

    while True:
        print("\n" + st.accent("›") + " ", end="", flush=True)
        try:
            text = read("").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        cmd, _, arg = text.partition(" ")
        cmd = ALIASES.get(cmd.lower(), cmd.lower()) if cmd.startswith("/") else cmd
        arg = arg.strip()
        if cmd == "/cik":
            break
        if cmd == "/yardim":
            print("\n".join(f"  {k:<15}{st.dim(v)}" for k, v in HELP))
            continue
        if cmd == "/yeni":
            history = []
            note("Yeni sohbet.")
            continue
        if cmd == "/model":
            models = eng.list_models()
            chosen = pick(models, arg) if arg else None
            if chosen:
                name, history = chosen, []
                raw = not next(m for m in models if m["ad"] == name)["sohbet"]
                note(f"Model: {name}. Yeni sohbet başladı." + (" Ham model: sohbet etmez, metni devam ettirir." if raw else ""))
            else:
                if arg:
                    print(st.dim(f"  Model bulunamadı: {arg}"))
                print(model_table(models, name, st))
            continue
        if cmd == "/sicaklik":
            try:
                temp = min(1.5, max(0.1, float(arg.replace(",", "."))))
                note(f"Sıcaklık: {num(temp)}")
            except ValueError:
                note("Örnek: /sicaklik 0.8")
            continue
        if cmd.startswith("/"):
            note("Bilinmeyen komut. /yardim yaz.")
            continue
        if not text:
            continue
        history.append({"role": "user", "content": text})
        print()
        reply = ""
        gen = eng.stream(history, name, temperature=temp, max_new_tokens=args.max_token)
        try:
            for piece in gen:
                reply += piece
                print(piece, end="", flush=True)
        except KeyboardInterrupt:
            print(st.dim("  durduruldu"), end="")
        finally:
            gen.close()
        print()
        history.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()
