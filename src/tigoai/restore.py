"""Turkce karakter onarici: ASCII yazilmis metne ı, ş, ğ, ç, ö, ü harflerini geri koyar.

Egitim gerektirmez. Aday kelimeler sozlukten gelir (egitim verisindeki kelime bicimleri, en sik once).
Sozlukte olmayan kelimede sozlukteki en uzun on parca + kalan harflerin butun aksan bilesimleri denenir.
Ham dil modeli adaylari baglamla puanlar (isin aramasi). Her aday kelime egitimdeki gibi kendi basina
tokenlanir; token duzeyinde kisitli secim kanonik tokenizasyonu bozuyor ve basarisiz oluyordu.
Kullanicinin yazdigi Turkce harflere dokunulmaz, sadece ASCII harfler degisebilir.

Komutlar:
    python -m tigoai.restore sozluk                    # data/sozluk.tsv (egitim .bin dosyalarindan)
    python -m tigoai.restore duzelt "bugun hava cok guzel"
    python -m tigoai.restore olc --cihaz cpu --thread 2  # held-out paragraflarda dogruluk ve hiz
    python -m tigoai.restore olc --sohbet orta-sohbet --bozma karisik  # sohbet modelinin "Düzelt:" goreviyle
    python -m tigoai.restore duzelt --sohbet orta-sohbet "yanlız bugun cok guzel"  # metni sohbet modeli duzeltir

Olcum (60 held-out paragraf): isin 1 ile isin 4 ayni dogrulukta, 4 kat hizli; 24 token baglam yetiyor.
2026-12-17, bitmis orta ile: onarici %98.5 (karisik bozmada %90.0); orta-sohbet "Düzelt:" ikisinde de %77
(donguye giriyor, metni yeniden yaziyor). Bu yuzden /duzelt onariciyi kullanir; models/duzeltici/ altinda uzman
model varsa onarici ciktisini o da duzeltir (bkz. uzman.py).
"""
from __future__ import annotations

import argparse
import difflib
import random
import re
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from . import paths
from .model import GPT, KVCache, ModelConfig, generate, load_model_file
from .tokenizer import TigoTokenizer

FOLD = str.maketrans("ıİşŞğĞçÇöÖüÜâÂîÎûÛ", "iIsSgGcCoOuUaAiIuU")
AMB = {"i": "ı", "I": "İ", "s": "ş", "S": "Ş", "g": "ğ", "G": "Ğ", "c": "ç", "C": "Ç", "o": "ö", "O": "Ö",
       "u": "ü", "U": "Ü"}
TR_CHARS = frozenset("ıİşŞğĞçÇöÖüÜ")
WORD = re.compile(r"^(\W*)(.*?)(\W*)$", re.S)  # bas noktalama, kelime, son noktalama
PIECE = re.compile(r"(\s*)(\S+)")  # onundeki bosluk + kelime: bosluklar aynen korunur
SKIP = re.compile(r"[/@#\\_=<>{}\[\]|~^`]|www\.")  # adres, etiket, kod: dokunma ("1916'nin" gibi sayi+ek onarilir)
MAX_FORMS, PREFIX_FORMS, MAX_AMB, MAX_CANDS, MAX_WORD = 8, 3, 8, 64, 60


def fold(text: str) -> str:
    return text.translate(FOLD)


def consistent(typed: str, form: str) -> bool:
    """Aday, kullanicinin yazdigi ASCII disi harfleri aynen korumali (katlanmis halleri zaten esit)."""
    return all(t == f or t.isascii() for t, f in zip(typed, form))


def accent_variants(text: str, max_amb: int = MAX_AMB) -> list[str]:
    """ASCII belirsiz harflerin (ilk max_amb tanesi) butun Turkce bilesimleri; ilki yazildigi gibi."""
    pos = [i for i, ch in enumerate(text) if ch in AMB][:max_amb]
    out = []
    for mask in range(1 << len(pos)):
        chars = list(text)
        for bit, i in enumerate(pos):
            if mask >> bit & 1:
                chars[i] = AMB[chars[i]]
        out.append("".join(chars))
    return out


# --------------------------------------------------------------------- sozluk
def build_lexicon(out: Path | None = None, n_tokens: int = 40_000_000, chunk: int = 1_000_000,
                  min_count: int = 2) -> int:
    """Egitim .bin dosyalarina yayilmis parcalardan kelime bicimi sayar (val.bin kullanilmaz)."""
    from .train import committed_tokens

    tok = TigoTokenizer(paths.TOKENIZER_PATH)
    done, counts = committed_tokens(), Counter()
    for name, share in (("wiki.bin", 0.375), ("fineweb.bin", 0.625)):
        n = done.get(name, 0)
        if n <= 0:
            continue
        arr = np.memmap(paths.PRETRAIN_DIR / name, dtype=np.uint16, mode="r", shape=(n,))
        parts = max(1, int(n_tokens * share) // chunk)
        step = max(chunk, n // parts)
        for start in range(0, min(n, parts * step), step):
            text = tok.decode(arr[start : start + chunk].tolist())
            counts.update(m.group(2) for m in map(WORD.match, text.split()) if m.group(2))
    if not counts:
        raise SystemExit("Egitim verisi yok: once 'python -m tigoai.data_prep tokenize'.")
    out = out or paths.LEXICON_PATH
    tmp = out.with_suffix(".tmp")
    kept = 0
    with open(tmp, "w", encoding="utf-8") as f:
        for word, c in counts.most_common():
            if c < min_count:
                break
            if len(word) <= MAX_WORD and not SKIP.search(word) and not any(ch.isdigit() for ch in word):
                f.write(f"{word}\t{c}\n")
                kept += 1
    tmp.replace(out)
    return kept


def load_lexicon(path: Path | None = None) -> dict[str, list[str]]:
    """katlanmis bicim -> en sik once en fazla MAX_FORMS bicim."""
    path = path or paths.LEXICON_PATH
    if not path.exists():
        raise FileNotFoundError(f"Sözlük yok ({path.name}). Önce 'python -m tigoai.restore sozluk' çalıştır.")
    lex: dict[str, list[str]] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            word = line.split("\t", 1)[0]
            forms = lex.setdefault(fold(word), [])
            if len(forms) < MAX_FORMS:
                forms.append(word)
    return lex


LEX_MIN = 100  # bozmada "okulda -> okul da" ayirmasi, uzman birlestirmesinde "gecerli kelime" esigi


def tr_lower(text: str) -> str:
    return text.replace("I", "ı").replace("İ", "i").lower()


def load_lexset(min_count: int = LEX_MIN) -> frozenset[str]:
    """Sozlukte (en sik once sirali) en az min_count gecen bicimler, kucuk harfle."""
    if not paths.LEXICON_PATH.exists():
        return frozenset()
    words = set()
    with open(paths.LEXICON_PATH, encoding="utf-8") as f:
        for line in f:
            word, _, count = line.rstrip("\n").partition("\t")
            if int(count) < min_count:
                break
            words.add(tr_lower(word))
    return frozenset(words)


# --------------------------------------------------------------------- puanlama
@torch.no_grad()
def score(model: GPT, ctx: list[int], cands: list[list[int]], chunk: int = 64) -> list[float]:
    """Her aday icin log P(aday | baglam). Baglam bir kez islenir, KV onbellegi adaylara kopyalanir."""
    dev = model.rope_cos.device
    n_ctx = len(ctx)
    cache = KVCache(model.cfg.n_layer, n_ctx + max(map(len, cands)))
    first = torch.log_softmax(model(torch.tensor([ctx], device=dev), cache=cache, last_only=True)[0, -1].float(), -1)
    out: list[float] = []
    for s in range(0, len(cands), chunk):
        part = cands[s : s + chunk]
        total = first[torch.tensor([c[0] for c in part], device=dev)]
        tail = max(map(len, part)) - 1
        if tail > 0:
            big = KVCache(model.cfg.n_layer, n_ctx + tail)
            shape = list(cache.k.shape)
            shape[1], shape[3] = len(part), n_ctx + tail
            big.k, big.v = cache.k.new_zeros(shape), cache.v.new_zeros(shape)
            big.k[:, :, :, :n_ctx] = cache.k[:, :, :, :n_ctx]
            big.v[:, :, :, :n_ctx] = cache.v[:, :, :, :n_ctx]
            big.pos = n_ctx
            x = torch.zeros(len(part), tail, dtype=torch.long)
            y = torch.zeros(len(part), tail, dtype=torch.long)
            m = torch.zeros(len(part), tail)
            for j, c in enumerate(part):  # sag dolgu: nedensel modelde onceki konumlari etkilemez
                if len(c) > 1:
                    x[j, : len(c) - 1] = torch.tensor(c[:-1])
                    y[j, : len(c) - 1] = torch.tensor(c[1:])
                    m[j, : len(c) - 1] = 1
            lp = torch.log_softmax(model(x.to(dev), cache=big).float(), -1)
            total = total + (lp.gather(-1, y.to(dev).unsqueeze(-1)).squeeze(-1) * m.to(dev)).sum(-1)
        out += total.tolist()
    return out


def load_scorer(spec: str | None, device: str, dtype: torch.dtype, model_dir: Path | None = None) -> GPT:
    """spec: models/ adi, .pt model dosyasi ya da egitim checkpoint'i. Bos: en buyuk ham model."""
    model_dir = model_dir or paths.MODEL_DIR
    if spec is None:
        from .engine import ChatEngine

        found = ChatEngine(model_dir=model_dir, device="cpu").list_models()
        if not found:
            raise FileNotFoundError("Model yok: önce eğitim gerekli.")
        found.sort(key=lambda m: (not m["sohbet"], m["parametre_M"], m["token_B"]), reverse=True)
        spec = found[0]["ad"]
    path = model_dir / f"{spec}.pt"
    if not path.exists():
        path = Path(spec)
    try:
        return load_model_file(path, device=device, dtype=dtype)
    except KeyError:  # egitim checkpoint'i (checkpoints/<kosu>/latest.pt): agirliklar "model" altinda
        pass
    obj = torch.load(path, map_location="cpu", weights_only=True)
    model = GPT(ModelConfig(**obj["model_config"]))
    model.load_state_dict(obj["model"])
    model = model.to(device=device, dtype=dtype)
    model.rope_cos, model.rope_sin = model.rope_cos.float(), model.rope_sin.float()
    return model.eval()


# --------------------------------------------------------------------- onarici
class Restorer:
    def __init__(self, model: GPT | str | None = None, lexicon: dict | Path | None = None,
                 tokenizer: TigoTokenizer | Path | None = None, device: str | None = None,
                 beam: int = 1, ctx: int = 24, model_dir: Path | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.lex = lexicon if isinstance(lexicon, dict) else load_lexicon(lexicon)  # once: eksikse hemen hata
        self.tok = tokenizer if isinstance(tokenizer, TigoTokenizer) else TigoTokenizer(tokenizer or paths.TOKENIZER_PATH)
        self.model = model if isinstance(model, GPT) else load_scorer(model, self.device, dtype, model_dir)
        self.beam, self.ctx = beam, ctx
        self.lock = threading.Lock()

    def candidates(self, core: str) -> list[str]:
        """Bir kelimenin adaylari: sozluk bicimleri ya da on parca + aksan bilesimleri; yazilan hal hep var."""
        key = fold(core)
        forms = [f for f in self.lex.get(key, ()) if consistent(core, f)]
        if not forms:
            forms = self._unknown(core, key)
        if core not in forms:
            forms = forms[: MAX_CANDS - 1] + [core]
        return forms[:MAX_CANDS]

    def _unknown(self, core: str, key: str) -> list[str]:
        for cut in range(len(core) - 1, 1, -1):  # Turkce ek alir: bilinen en uzun on parca
            heads = [f for f in self.lex.get(key[:cut], ()) if consistent(core[:cut], f)][:PREFIX_FORMS]
            if heads:
                return [h + t for h in heads for t in accent_variants(core[cut:])][:MAX_CANDS]
        return accent_variants(core)[:MAX_CANDS]

    def options(self, raw: str) -> list[str]:
        if len(raw) > MAX_WORD or SKIP.search(raw):
            return [raw]
        pre, core, suf = WORD.match(raw).groups()
        return [pre + c + suf for c in self.candidates(core)] if core else [raw]

    def unigram(self, text: str) -> str:
        """Karsilastirma icin: baglamsiz, her kelimede sozlugun en sik bicimi."""
        return "".join(sep + self.options(raw)[0] for sep, raw in PIECE.findall(text)) + _trailing(text)

    def restore(self, text: str) -> str:
        with self.lock:
            return self._restore(text)

    def _restore(self, text: str) -> str:
        beams: list[tuple[float, list[int], list[str]]] = [(0.0, [self.tok.bos_id], [])]
        for sep, raw in PIECE.findall(text):
            words = self.options(raw)
            encs = [self.tok.encode(sep + w) for w in words]
            if len(words) == 1:
                beams = [(sc, (ids + encs[0])[-self.ctx :], out + [sep + words[0]]) for sc, ids, out in beams]
                continue
            nxt = []
            for sc, ids, out in beams:
                for w, e, s in zip(words, encs, score(self.model, ids, encs)):
                    nxt.append((sc + s, (ids + e)[-self.ctx :], out + [sep + w]))
            nxt.sort(key=lambda b: -b[0])
            beams = nxt[: self.beam]
        return "".join(beams[0][2]) + _trailing(text)


def _trailing(text: str) -> str:
    return text[len(text.rstrip()):] if text.strip() else text


SENT_END = re.compile(r"(?<=[.!?…;:])\s+")


def chunk_text(text: str, max_chars: int = 200) -> list[str]:
    """Metni en fazla max_chars harflik cumle gruplarina boler; noktalama yoksa kelime sinirindan."""
    pieces = []
    for s in SENT_END.split(text.strip()):
        while len(s) > max_chars:
            cut = s.rfind(" ", 0, max_chars)
            cut = cut if cut > 0 else max_chars
            pieces.append(s[:cut])
            s = s[cut:].strip()
        if s:
            pieces.append(s)
    out: list[str] = []
    for p in pieces:
        if out and len(out[-1]) + 1 + len(p) <= max_chars:
            out[-1] += " " + p
        else:
            out.append(p)
    return out


class ChatFixer:
    """Sohbet modelinin "Düzelt:" gorevi (SFT'de ogrenildi, bkz. sft_data.duzelt_pairs); Restorer ile ayni
    arayuz: restore(metin) -> metin. Acgozlu secim ve tekrar cezasi yok: cevap girdiyi buyuk olcude kopyalar,
    tekrar cezasi kopyalanacak tokenleri cezalandirirdi. Her satir egitimdeki gibi kisa parcalara bolunur
    (duzelt parcalari ortalama 167 harf): 700 harflik paragrafta model donguye girip metni yeniden yaziyordu."""

    def __init__(self, model: GPT | str, tokenizer: TigoTokenizer | Path | None = None, device: str | None = None,
                 template: str = "Düzelt: {}", max_chars: int = 200, model_dir: Path | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.tok = tokenizer if isinstance(tokenizer, TigoTokenizer) else TigoTokenizer(tokenizer or paths.TOKENIZER_PATH)
        self.model = model if isinstance(model, GPT) else load_scorer(model, self.device, dtype, model_dir)
        self.template, self.max_chars = template, max_chars
        self.lock = threading.Lock()

    def restore(self, text: str) -> str:
        if not text.strip():
            return text
        return "\n".join(" ".join(self._fix(c) for c in chunk_text(line, self.max_chars)) if line.strip() else line
                         for line in text.split("\n"))

    def _fix(self, chunk: str) -> str:
        tok = self.tok
        ids = tok.render_chat([{"role": "user", "content": self.template.format(chunk)}])
        budget = len(tok.encode(chunk)) * 3 // 2 + 16
        with self.lock:
            out = list(generate(self.model, ids, budget, stop_ids={tok.end_id, tok.bos_id, tok.user_id},
                                temperature=0.0, rep_penalty=1.0))
        return tok.decode(out).strip()


# --------------------------------------------------------------------- olcum
def held_out_paragraphs(tok: TigoTokenizer, n: int = 60, seed: int = 0) -> list[str]:
    """val.bin'den (egitimde hic gorulmedi) Turkce harfi bol paragraflar."""
    val = np.fromfile(paths.PRETRAIN_DIR / "val.bin", dtype=np.uint16)[:1_500_000]
    paras = []
    for doc in np.split(val, np.where(val == tok.bos_id)[0]):
        for para in tok.decode(doc.tolist()).split("\n"):
            para = " ".join(para.split())
            if 250 <= len(para) <= 700 and sum(c in TR_CHARS for c in para) >= 5:
                paras.append(para)
    random.Random(seed).shuffle(paras)
    return paras[:n]


def aligned_hits(gold: list[str], out: list[str]) -> list[bool]:
    """Her altin kelime icin: ciktida hizali karsiligi ayni mi. Bosluk duzeltmesi kelime sayisini
    degistirse de sonraki kelimeler kaymaz (zip ile karsilastirma kayardi)."""
    hit = [False] * len(gold)
    for blk in difflib.SequenceMatcher(None, gold, out, autojunk=False).get_matching_blocks():
        hit[blk.a : blk.a + blk.size] = [True] * blk.size
    return hit


def loose_words(text: str) -> list[str]:
    """Buyuk/kucuk harf ve noktalama sayilmadan kelimeler; kesme isareti kalir (Ankara'da ile Ankarada ayri)."""
    low = text.replace("I", "ı").replace("İ", "i").lower().replace("’", "'")
    return [w for w in (re.sub(r"[^\w']", "", x) for x in low.split()) if w]


def diff_samples(gold: list[str], out: list[str], k: int) -> list[str]:
    res = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, gold, out, autojunk=False).get_opcodes():
        if tag != "equal" and len(res) < k:
            res.append(f"{' '.join(out[j1:j2])[:60] or '∅'} (doğrusu {' '.join(gold[i1:i2])[:60] or '∅'})")
    return res


METHODS = {"girdi": "bozuk girdi, dokunma", "sozluk": "sözlük, en sık biçim", "onarici": "onarıcı",
           "sohbet": "sohbet modeli Düzelt:"}


def evaluate(r: Restorer, n: int = 60, fixer: ChatFixer | None = None, bozma: str = "ascii",
             paras: list[str] | None = None, seed: int = 0) -> dict:
    """Held-out paragraflari boz, her yontemle onar, ozgun metinle kelime kelime karsilastir.
    bozma: ascii (Turkce harfler katlanir) ya da karisik (duzelt egitimindeki kurallar: yazim hatasi, bosluk,
    kucuk harf, noktalama, katlama; bkz. sft_data.corrupt). Donus: yontem -> kelime dogrulugu."""
    paras = paras if paras is not None else held_out_paragraphs(r.tok, n)
    if bozma == "karisik":
        from .sft_data import corrupt, load_lexset

        rng, lexset = random.Random(seed), load_lexset()
        inputs = [corrupt(p, rng, lexset)[0] for p in paras]
    else:
        inputs = [fold(p) for p in paras]
    fns = {"girdi": lambda s: s, "sozluk": r.unigram, "onarici": r.restore}
    if fixer is not None:
        fns["sohbet"] = fixer.restore
    st = {k: {"ok": 0, "tr": 0, "gevsek": 0, "sn": 0.0, "hata": []} for k in fns}
    total = n_tr = n_loose = 0
    for para, bad in zip(paras, inputs):
        gold, gold_loose = para.split(), loose_words(para)
        has_tr = [any(c in TR_CHARS for c in w) for w in gold]
        total, n_tr, n_loose = total + len(gold), n_tr + sum(has_tr), n_loose + len(gold_loose)
        for key, fn in fns.items():
            t0 = time.time()
            out = fn(bad)
            s = st[key]
            s["sn"] += time.time() - t0
            hit = aligned_hits(gold, out.split())
            s["ok"] += sum(hit)
            s["tr"] += sum(h and t for h, t in zip(hit, has_tr))
            s["gevsek"] += sum(aligned_hits(gold_loose, loose_words(out)))
            if key in ("onarici", "sohbet"):
                s["hata"] += diff_samples(gold, out.split(), 8 - len(s["hata"]))
    pct = lambda a, b: 100 * a / max(1, b)
    print(f"{len(paras)} paragraf, {total} kelime ({n_tr} Türkçe harfli) | bozma: {bozma} | {r.device}"
          f" | gevşek: büyük/küçük harf ve noktalama sayılmaz")
    for key, s in st.items():
        print(f"  {METHODS[key]:22s} kelime %{pct(s['ok'], total):5.1f} | Türkçe harfli %{pct(s['tr'], n_tr):5.1f}"
              f" | gevşek %{pct(s['gevsek'], n_loose):5.1f} | paragraf başı {s['sn'] / max(1, len(paras)):.2f} sn")
    for key in ("onarici", "sohbet"):
        if key in st:
            print(f"  {METHODS[key]} hataları: " + " | ".join(st[key]["hata"]))
    return {k: s["ok"] / max(1, total) for k, s in st.items()}


def main(argv: list[str] | None = None) -> None:
    from .train import parse_tokens

    ap = argparse.ArgumentParser(description="TigoAI Türkçe karakter onarıcı")
    ap.add_argument("komut", choices=["sozluk", "duzelt", "olc"])
    ap.add_argument("metin", nargs="*", help="duzelt: metin (bos ise standart girdiden okunur)")
    ap.add_argument("--model", help="models/ adi ya da .pt yolu (checkpoint da olur); bos: en buyuk ham model")
    ap.add_argument("--isin", type=int, default=1, help="isin genisligi")
    ap.add_argument("--baglam", type=int, default=24, help="puanlamada bakilan onceki token sayisi")
    ap.add_argument("--adet", type=int, default=60, help="olc: paragraf sayisi")
    ap.add_argument("--cihaz", choices=["cuda", "cpu"])
    ap.add_argument("--thread", type=int, help="CPU thread sayisi (VDS benzetimi)")
    ap.add_argument("--token", default="40M", help="sozluk: okunacak egitim tokeni, or. 40M")
    ap.add_argument("--sohbet", help="sohbet modelinin 'Düzelt:' gorevi (models/ adi, or. orta-sohbet); "
                                     "olc: onariciyla karsilastirir, duzelt: metni bu model duzeltir")
    ap.add_argument("--bozma", choices=["ascii", "karisik"], default="ascii",
                    help="olc: ascii (Turkce harfler katlanir) ya da karisik (duzelt egitimindeki bozma kurallari)")
    args = ap.parse_args(argv)
    if args.komut == "sozluk":
        t = time.time()
        kept = build_lexicon(n_tokens=parse_tokens(args.token))
        print(f"Sözlük hazır: {paths.LEXICON_PATH} | {kept:,} biçim | {time.time() - t:.0f} sn")
        return
    if args.thread:
        torch.set_num_threads(args.thread)
    if args.komut == "duzelt" and args.sohbet:
        print(ChatFixer(args.sohbet, device=args.cihaz).restore(" ".join(args.metin) or sys.stdin.read()))
        return
    r = Restorer(args.model, device=args.cihaz, beam=args.isin, ctx=args.baglam)
    if args.komut == "duzelt":
        print(r.restore(" ".join(args.metin) if args.metin else sys.stdin.read()))
    else:
        fixer = ChatFixer(args.sohbet, tokenizer=r.tok, device=r.device) if args.sohbet else None
        evaluate(r, args.adet, fixer, args.bozma)


if __name__ == "__main__":
    main()
