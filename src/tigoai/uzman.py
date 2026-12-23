"""Uzman duzeltici zinciri: onarici + uzman model + sinirli birlestirme. /duzelt bunu kullanir.

Uzman, ham modelin yalniz "Düzelt:" goreviyle ince ayarlanmis halidir (kurallarla bozulmus 1.2M Vikipedi
parcasi, python -m tigoai.sft --veri ile). Once onarici Turkce harfleri koyar, sonra uzman onun ciktisini
400 harflik parcalarda duzeltir. Birlestirme uzmandan yalniz guvenli degisiklikleri alir:
- buyuk/kucuk harf, noktalama, kesme isareti (harfler ayni kalmissa),
- bosluk (okul da -> okulda),
- sozlukte olmayan kelimede en fazla 2 harflik duzeltme (herkez -> herkes).
Turkce harf kararlari onaricida kalir. Gecerli kelimeyi yeniden yazma, kelime ekleme ve silme reddedilir.

Olcum 2026-12-23 (val.bin'den 200 paragraf, logs/uzman_raporu.txt EK bolumu). Yontem test ciktisindaki hata
analizinden sonra, testten once ayri 100 paragrafta secildi. mini2 onarici + duzeltici-mini2-lr03: ascii %97.9
(onarici %98.6), karisik bozmada %91.5 (onarici %86.3). 2 CPU thread'de 58 kelimelik paragraf 1.25 sn.
"""
from __future__ import annotations

import difflib
import re
from pathlib import Path

from . import paths
from .restore import ChatFixer, Restorer, fold, load_lexset, tr_lower

DEFAULT = "duzeltici/duzeltici-mini2-lr03"  # models/ altinda; models/*.json disinda oldugu icin sohbet listesinde yok
CHUNK = 400  # harf; 200'de cumle ortasindan kesilen parcaya nokta koyup sonrakini buyuk harfle basliyordu
NONWORD = re.compile(r"[^\w]")


def _core(word: str) -> str:
    return tr_lower(NONWORD.sub("", word))


def lev(a: str, b: str) -> int:
    """Duzenleme uzakligi: harf ekleme, silme ve degistirme birer adim."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def merge_fix(restored: str, fixed: str, lexset: frozenset | set) -> str:
    """Tek satir: onarici ciktisi ile uzmanin onun uzerine yazdigi metni kelime kelime hizalar (anahtar: kucuk
    harf, noktalamasiz, Turkce harfler katlanmis) ve uzmandan yalniz guvenli degisiklikleri alir."""
    R, U = restored.split(), fixed.split()
    kr, ku = [fold(_core(w)) for w in R], [fold(_core(w)) for w in U]
    out: list[str] = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, kr, ku, autojunk=False).get_opcodes():
        if tag == "equal":  # harfler ayniysa uzman (buyuk/kucuk harf, noktalama); aksan farkinda onarici
            out.extend(u if _core(u) == _core(r) else r for r, u in zip(R[i1:i2], U[j1:j2]))
        elif tag == "replace" and "".join(kr[i1:i2]) == "".join(ku[j1:j2]):  # yalniz bosluk degismis
            out.extend(U[j1:j2])
        elif (tag == "replace" and i2 - i1 == 1 and j2 - j1 == 1 and _core(R[i1]) not in lexset
              and lev(kr[i1], ku[j1]) <= 2):  # sozlukte olmayan kelimede kucuk yazim duzeltmesi
            out.append(U[j1])
        else:  # gecerli kelimeyi degistirme, kelime ekleme ya da silme: onarici kalir
            out.extend(R[i1:i2])
    return " ".join(out)


class FixChain:
    """Restorer ile ayni arayuz: restore(metin) -> metin. Satirlar ve satir basi/sonu bosluklari korunur,
    satir icindeki bosluklar teke iner."""

    def __init__(self, restorer, fixer, lexset: frozenset | set | None = None):
        self.restorer, self.fixer = restorer, fixer
        self.lexset = load_lexset() if lexset is None else lexset

    def restore(self, text: str) -> str:
        lines = []
        for line in self.restorer.restore(text).split("\n"):
            body = line.strip()
            if body:  # uzman yeni satir uretse bile satirlar kaymasin
                fixed = merge_fix(body, self.fixer.restore(body).replace("\n", " "), self.lexset)
                line = line[: len(line) - len(line.lstrip())] + fixed + line[len(line.rstrip()):]
            lines.append(line)
        return "\n".join(lines)


def build_fixer(restorer_model: str | None = None, uzman: str | None = None, tokenizer=None,
                model_dir: Path | None = None, device: str | None = None):
    """/duzelt icin duzeltici. restorer_model: onaricinin models/ adi (bos: en buyuk ham model).
    uzman: models/ altindaki ad ya da .pt yolu; bos: DEFAULT varsa zincir, yoksa yalniz onarici; "yok": yalniz onarici."""
    model_dir = model_dir or paths.MODEL_DIR
    restorer = Restorer(restorer_model, tokenizer=tokenizer, model_dir=model_dir, device=device)
    if uzman is None:
        uzman = DEFAULT if (model_dir / f"{DEFAULT}.pt").exists() else "yok"
    if uzman == "yok":
        return restorer
    fixer = ChatFixer(uzman, tokenizer=restorer.tok, device=restorer.device, max_chars=CHUNK, model_dir=model_dir)
    return FixChain(restorer, fixer)
