"""Terminalden (cmd) sade sohbet.

Ornek: python -m tigoai.chat_cli --model mini-sohbet
Bos satirda '/' yazinca komut menusu acilir: en ustte arama satiri, ok tuslari ya da fareyle secim.
Komutlar elle de yazilir: /yeni, /model 2, /sicaklik 0.8, /duzelt metin, /yardim, /cik
Cevap yazilirken Ctrl+C cevabi durdurur; bos satirda Ctrl+C cikar.
"""
from __future__ import annotations

import argparse
import contextlib
import os
import sys
from typing import Callable

from .engine import ChatEngine
from .uzman import build_fixer

# (komut, aciklama, tur): 'calistir' hemen calisir, 'deger' satira yazilip deger bekler, 'model' model listesini acar
COMMANDS = [
    ("/yeni", "Yeni sohbet başlat", "calistir"),
    ("/model", "Modeli değiştir", "model"),
    ("/sicaklik", "Yaratıcılığı ayarla, 0,1 ile 1,5 arası", "deger"),
    ("/yardim", "Komutları göster", "calistir"),
    ("/duzelt", "Türkçe harfleri geri koy: cok guzel → çok güzel", "deger"),
    ("/cik", "Çıkış", "calistir"),
]
ALIASES = {"/": "/yardim", "/yardım": "/yardim", "/?": "/yardim", "/çık": "/cik", "/çik": "/cik", "/q": "/cik",
           "/sıcaklık": "/sicaklik", "/düzelt": "/duzelt"}
HINT = "↑↓ seç  Enter onayla  Tab tamamla  Esc kapat"
ACCENT = "#5ebab0"  # web arayuzundeki teal
_FOLD = str.maketrans("ıİşŞçÇğĞöÖüÜ", "iissccggoouu")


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
        return self._wrap("38;2;94;186;176", text)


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


def fold(text: str) -> str:
    return text.translate(_FOLD).lower()


def filter_items(items: list[tuple[str, str, str]], query: str) -> list[tuple[str, str, str]]:
    """Arama: once bastan eslesenler, sonra icinde gecenler; Turkce harfe duyarsiz."""
    q = fold(query.strip()).lstrip("/")
    if not q:
        return list(items)
    head = [it for it in items if fold(it[0]).lstrip("/").startswith(q)]
    return head + [it for it in items if it not in head and q in fold(f"{it[0]} {it[1]}")]


@contextlib.contextmanager
def console_mode_kept():
    """Konsol giris kipini sakla, cikista geri yukle (menu acikken QuickEdit kapatiliyor)."""
    if os.name != "nt":
        yield None
        return
    import ctypes

    k32 = ctypes.windll.kernel32
    handle, mode = k32.GetStdHandle(-10), ctypes.c_uint32()
    saved = mode.value if k32.GetConsoleMode(handle, ctypes.byref(mode)) else None
    try:
        yield saved
    finally:
        if saved is not None:
            k32.SetConsoleMode(handle, saved)


class MenuPrompt:
    """Tek satir okur. Bos satirda '/' komut menusunu acar: ustte arama satiri, altinda liste.

    Ok tuslari ve fare tekeri secer, Enter ya da tiklama onaylar, Tab ya da bosluk komutu satira yazar,
    Esc kapatir. /model secilince model listesi ayni sekilde acilir.
    """

    MAX_ROWS = 8

    def __init__(self, list_models: Callable[[], list[dict]], current: Callable[[], str], prompt: str = "› "):
        from prompt_toolkit.application import Application
        from prompt_toolkit.buffer import Buffer
        from prompt_toolkit.filters import Condition
        from prompt_toolkit.layout import ConditionalContainer, HSplit, Layout, Window
        from prompt_toolkit.layout.controls import BufferControl, FormattedTextControl
        from prompt_toolkit.layout.processors import AfterInput, BeforeInput
        from prompt_toolkit.styles import Style as PtStyle

        self.list_models, self.current, self.prompt = list_models, current, prompt
        self.mode: str | None = None  # None: normal satir; 'komut' ya da 'model': menu acik
        self.items: list[tuple[str, str, str]] = []
        self.index = 0
        self._saved_mode: int | None = None
        self.buf = Buffer(multiline=False, on_text_changed=lambda _: setattr(self, "index", 0))
        is_open = Condition(lambda: self.mode is not None)
        line = BufferControl(self.buf, input_processors=[BeforeInput(self._prefix), AfterInput(self._placeholder)])
        self.app = Application(
            layout=Layout(HSplit([
                Window(line, dont_extend_height=True, wrap_lines=True),
                ConditionalContainer(Window(FormattedTextControl(self._menu), dont_extend_height=True), filter=is_open),
            ])),
            key_bindings=self._bindings(is_open, Condition(lambda: not self.buf.text)),
            style=PtStyle.from_dict({"prompt": ACCENT, "pointer": f"{ACCENT} bold", "selected": f"{ACCENT} bold",
                                     "desc": "#8a8a8a", "hint": "#6c6c6c"}),
            mouse_support=is_open,
            full_screen=False,
        )

    def run(self) -> str:
        with console_mode_kept() as self._saved_mode:
            return self.app.run()

    def _quick_edit(self, off: bool) -> None:
        """Eski cmd penceresi (conhost): menu acikken QuickEdit kapali ki tiklama metin secmesin, menuye gitsin."""
        if self._saved_mode is None:
            return
        import ctypes

        k32 = ctypes.windll.kernel32
        handle, cur = k32.GetStdHandle(-10), ctypes.c_uint32()
        if k32.GetConsoleMode(handle, ctypes.byref(cur)):
            keep = 0x10 if off else self._saved_mode & 0x50  # fare girisi (0x10), QuickEdit (0x40)
            k32.SetConsoleMode(handle, (cur.value & ~0x50) | 0x80 | keep)

    # ------------------------------------------------------------ durum
    def matches(self) -> list[tuple[str, str, str]]:
        return filter_items(self.items, self.buf.text) if self.mode else []

    def open(self, mode: str) -> None:
        self._quick_edit(off=True)
        self.mode = mode
        self.buf.reset()
        if mode == "komut":
            self.items, self.index = COMMANDS, 0
            return
        cur = self.current()
        self.items = [(m["ad"], f"{num(m['parametre_M'])}M {'sohbet' if m['sohbet'] else 'ham'}"
                       + ("  seçili" if m["ad"] == cur else ""), "secim") for m in self.list_models()]
        self.index = next((i for i, it in enumerate(self.items) if it[0] == cur), 0)

    def close(self, text: str = "") -> None:
        self._quick_edit(off=False)
        self.mode = None
        self.buf.text = text
        self.buf.cursor_position = len(text)

    def move(self, step: int) -> None:
        n = len(self.matches())
        if n:
            self.index = (self.index + step) % n

    def choose(self, i: int | None = None) -> None:
        found = self.matches()
        if not found:
            return
        label, _, kind = found[self.index if i is None else i]
        if kind == "model":
            self.open("model")
        elif kind == "deger":
            self.close(label + " ")
        else:
            self.finish(f"/model {label}" if kind == "secim" else label)

    def complete(self) -> None:
        found = self.matches()
        if found:
            label, _, kind = found[self.index]
            self.close(f"/model {label}" if kind == "secim" else label + " ")

    def finish(self, text: str) -> None:
        self.close(text)  # son cizimde menu yerine secilen satir kalsin
        self.app.exit(result=text)

    # ------------------------------------------------------------ cizim ve tuslar
    def _prefix(self):
        return [("class:prompt", self.prompt + {"komut": "/", "model": "model: "}.get(self.mode or "", ""))]

    def _placeholder(self):
        if self.mode and not self.buf.text:
            return [("class:hint", "komut ara" if self.mode == "komut" else "model ara")]
        return []

    def _click(self, i: int):
        from prompt_toolkit.mouse_events import MouseEventType

        def handler(ev):
            if ev.event_type == MouseEventType.MOUSE_UP:
                self.index = i
                self.choose(i)
            elif ev.event_type == MouseEventType.SCROLL_UP:
                self.move(-1)
            elif ev.event_type == MouseEventType.SCROLL_DOWN:
                self.move(1)
            else:
                return NotImplemented
            return None

        return handler

    def _menu(self):
        found = self.matches()
        if not found:
            return [("class:hint", "  sonuç yok\n"), ("class:hint", "  " + HINT)]
        first = max(0, self.index - self.MAX_ROWS + 1)
        width = max(len(it[0]) for it in found)
        out = []
        for i in range(first, min(len(found), first + self.MAX_ROWS)):
            label, desc, _ = found[i]
            on, click = i == self.index, self._click(i)
            out += [("class:pointer", "  ▸ " if on else "    ", click),
                    ("class:selected" if on else "", label.ljust(width), click),
                    ("class:desc", f"   {desc}", click), ("", "\n")]
        return out + [("class:hint", "  " + HINT)]

    def _bindings(self, is_open, empty):
        from prompt_toolkit.filters import Condition
        from prompt_toolkit.key_binding import KeyBindings

        kb = KeyBindings()
        kb.add("/", filter=~is_open & empty)(lambda e: self.open("komut"))
        kb.add("up", filter=is_open)(lambda e: self.move(-1))
        kb.add("down", filter=is_open)(lambda e: self.move(1))
        kb.add("enter", filter=is_open)(lambda e: self.choose())
        kb.add("tab", filter=is_open)(lambda e: self.complete())
        kb.add(" ", filter=is_open & Condition(lambda: self.mode == "komut"))(lambda e: self.complete())
        kb.add("escape", filter=is_open, eager=True)(lambda e: self.close())
        kb.add("backspace", filter=is_open & empty)(
            lambda e: self.open("komut") if self.mode == "model" else self.close())
        kb.add("enter", filter=~is_open)(lambda e: e.app.exit(result=self.buf.text))
        kb.add("c-c")(lambda e: e.app.exit(exception=KeyboardInterrupt))
        kb.add("c-d", filter=~is_open & empty)(lambda e: e.app.exit(exception=EOFError))
        return kb


def make_reader(eng: ChatEngine, current: Callable[[], str], st: Style) -> Callable[[str], str]:
    """Gercek terminalde menulu okuyucu; boru, test ya da kutuphane eksikse duz input()."""
    if sys.stdin.isatty() and sys.stdout.isatty():
        try:
            import prompt_toolkit  # noqa: F401

            return lambda prompt: MenuPrompt(eng.list_models, current, prompt).run()
        except ImportError:
            pass

    def plain(prompt: str) -> str:
        print(st.accent(prompt.rstrip()) + " ", end="", flush=True)
        return input()

    return plain


def main(argv: list[str] | None = None, engine: ChatEngine | None = None,
         read: Callable[[str], str] | None = None, restorer=None) -> None:
    """restorer: restore(metin) -> metin olan nesne; bos ise ilk /duzelt'te yuklenir."""
    ap = argparse.ArgumentParser(description="TigoAI terminal sohbeti")
    ap.add_argument("--model", help="models/ icindeki ad (bos: en buyuk sohbet modeli, ayni boyda en yeni)")
    ap.add_argument("--sicaklik", type=float, default=0.7)
    ap.add_argument("--max-token", type=int, default=300)
    ap.add_argument("--uzman", help="/duzelt icin uzman duzeltici (bos: varsayilan uzman varsa o; 'yok': yalniz onarici)")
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
    print(st.dim("Komutlar için / yaz. Cevap yazılırken Ctrl+C durdurur."))
    read = read or make_reader(eng, lambda: name, st)
    history: list[dict] = []
    fixer = restorer

    def note(text: str) -> None:
        print(st.dim(f"  {text}"))

    while True:
        print()
        try:
            text = read("› ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        cmd, _, arg = text.partition(" ")
        cmd = ALIASES.get(cmd.lower(), cmd.lower()) if cmd.startswith("/") else cmd
        arg = arg.strip()
        if cmd == "/cik":
            break
        if cmd == "/yardim":
            rows = [(c, d) for c, d, _ in COMMANDS] + [("/model 2", "Modeli numarayla seç"),
                                                       ("Ctrl+C", "Yazılan cevabı durdurur")]
            print("\n".join(f"  {k:<12}{st.dim(v)}" for k, v in rows))
            note("Boş satırda / yazınca menü açılır.")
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
        if cmd == "/duzelt":
            if not arg:
                note("Örnek: /duzelt bugun hava cok guzel")
                continue
            if fixer is None:
                note("Düzeltici yükleniyor, ilk sefer birkaç saniye sürer.")
                try:
                    fixer = build_fixer(uzman=args.uzman, tokenizer=eng.tokenizer_path, model_dir=eng.model_dir,
                                        device=eng.device)
                except FileNotFoundError as e:
                    note(str(e))
                    continue
            print(fixer.restore(arg))
            continue
        if cmd.startswith("/"):
            note("Bilinmeyen komut. / yazıp listeden seç.")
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
