"""Sohbet (SFT) verisi: acik Turkce setleri indir -> ortak formata cevir -> filtrele.
Ustune "duzelt" gorevi: egitim Vikipedi'sinden kurallarla bozulmus metin -> ozgun metin.
Istenmeden yapilan duzeltmeler atilir; sohbetlerin bir kisminda kullanici mesaji ozensiz yazilir (cevap ayni).

Cikti: data/sft/train.jsonl, data/sft/val.jsonl  ({"messages": [...], "kaynak": ...})
Komut: python -m tigoai.sft_data
"""
from __future__ import annotations

import csv
import difflib
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from . import paths
from .restore import fold

RAW = paths.SFT_DIR / "raw"
ATLAS_MAX = 100_000
IDENTITY_REPEAT = 50  # her soru bicimi; v2'de 20 tekrarla (bicimsiz) isim ogrenilmedi: p("Ben Tigo.") = 0.005
VAL_FRAC = 0.02

SOURCES = {
    # ad: (repo, dosya, lisans, not)
    "aya": ("CohereLabs/aya_dataset", "data/train-00000-of-00001.parquet", "Apache-2.0", "insan yazimi"),
    "turkish_sft": ("AlicanKiraz0/Turkish-SFT-Dataset-v1.0", "TR-part1-261025_v1-fixed.jsonl", "MIT", "sentetik"),
    "everyday": ("SoAp9035/everyday-conversations-tur", "everyday-conversations.json", "Apache-2.0", "sentetik, cok turlu"),
    "diyalog": ("alibayram/diyalog-dataset", "data/train-00000-of-00001.parquet", "Apache-2.0", "sentetik, cok turlu"),
    "wikirag": ("Metin/WikiRAG-TR", "data/train.csv", "Apache-2.0", "Vikipedi baglamli soru-cevap"),
    "atlas": ("AlicanKiraz0/Turkce-Atlas-Instruct", "train.chat.jsonl", "MIT", "sentetik"),
    "talimat": ("SoAp9035/turkish_instructions", "turkish_instructions.json", "Apache-2.0", "talimat-cevap"),
    "duzelt": ("HuggingFaceFW/finewiki", "wiki.bin", "CC BY-SA 4.0", "Vikipedi metni kurallarla bozuldu, cevap ozgun metin"),
}

# Kendini baska bir yapay zeka/sirket olarak tanitan ornekler atilir.
BRAND = re.compile(
    r"open\s?ai|chat\s?gpt|\bgpt-?\d|gemini|\bbard\b|anthropic|claude|\bllama|\bqwen|mistral|deepseek|"
    r"magibu|cohere|copilot|google tarafından (?:geliştiril|eğitil|oluşturul)",
    re.IGNORECASE,
)
FOLD_SENSITIVE = re.compile(r"[ıİşŞğĞ]")
LETTER = re.compile(r"[^\W\d_]")
# Istenmeden duzeltme: kullanici hatali bir metin yaziyor, cevap onun duzeltilmis hali (atlas'ta ~7.600 satir).
# Model bunlardan Turkce harfsiz soruyu cevaplamak yerine duzeltip geri yazmayi ogreniyordu.
CORRECTION_ASK = re.compile(r"d[uü]zelt|yaz[ıi]m|imla|hatal|hatas|noktalama|dil ?bilgisi|yeniden yaz|gramer|cümleyi|"
                            r"metni", re.IGNORECASE)
CORRECTION_NOTE = re.compile(r"Düzeltmeler:|olarak düzeltilmiştir", re.IGNORECASE)
ECHO_MIN = 0.95  # "kısaltma nedir?" -> "kısaltma EPA'dır." gibi soruyu tekrarlayan cevap 0.947, kalir


def path_of(name: str) -> Path:
    repo, fn, *_ = SOURCES[name]
    local = RAW / repo.replace("/", "__")
    return Path(hf_hub_download(repo, fn, repo_type="dataset", local_dir=local))


def read_jsonl(p: Path):
    with open(p, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def pair(user: str, assistant: str) -> list[dict]:
    return [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]


def load_source(name: str):
    if name == "duzelt":
        yield from duzelt_pairs()
        return
    p = path_of(name)
    if name == "aya":
        for r in pq.read_table(p, columns=["inputs", "targets", "language"]).to_pylist():
            if r["language"] == "Turkish":
                yield pair(r["inputs"], r["targets"])
    elif name in ("turkish_sft", "talimat"):
        for r in read_jsonl(p):
            yield pair(r.get("user", ""), r.get("assistant", ""))
    elif name == "everyday":
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
        for r in data:
            yield r["conversations"]
    elif name == "diyalog":
        for r in pq.read_table(p, columns=["conversations"]).to_pylist():
            yield r["conversations"]
    elif name == "wikirag":
        csv.field_size_limit(10**9)
        with open(p, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                yield pair(f"{r['context'].strip()}\n\nYukarıdaki metne göre cevapla: {r['question'].strip()}", r["answer"])
    elif name == "atlas":
        for r in read_jsonl(p):
            yield r["messages"]


def normalize(messages: list[dict]) -> list[dict] | None:
    """Sistem mesajlarini at, kullanici/asistan sirasini garanti et, asistanla bitir."""
    out: list[dict] = []
    for m in messages:
        role, content = m.get("role"), (m.get("content") or "").strip()
        if role not in ("user", "assistant") or not content:
            continue
        expected = "user" if len(out) % 2 == 0 else "assistant"
        if role != expected:
            if not out and role == "assistant":
                continue
            return None
        out.append({"role": role, "content": content})
    if len(out) % 2 == 1:
        out = out[:-1]
    return out or None


def looks_folded(text: str) -> bool:
    """'sirketin', 'disariya' gibi Turkce harfleri silinmis metin."""
    letters = len(LETTER.findall(text))
    return letters >= 200 and len(FOLD_SENSITIVE.findall(text)) / letters < 0.015


def letters_key(text: str) -> str:
    return re.sub(r"[\W_]+", "", fold(tr_lower(text)))


def is_echo(user: str, answer: str) -> bool:
    """Cevap, kullanicinin yazdiginin neredeyse aynisi (Turkce harf, buyuk harf, noktalama, bosluk sayilmaz)."""
    ku, ka = letters_key(user), letters_key(answer)
    if not ku or not 0.7 * len(ku) <= len(ka) <= 1.3 * len(ku) + 10:
        return False
    sm = difflib.SequenceMatcher(None, ku[:600], ka[:600], autojunk=False)
    return sm.quick_ratio() >= ECHO_MIN and sm.ratio() >= ECHO_MIN


def unasked_correction(messages: list[dict]) -> bool:
    return any(not CORRECTION_ASK.search(u["content"])
               and (CORRECTION_NOTE.search(a["content"]) or is_echo(u["content"], a["content"]))
               for u, a in zip(messages[::2], messages[1::2]))


def reject_reason(messages: list[dict]) -> str | None:
    answers = [m["content"] for m in messages if m["role"] == "assistant"]
    if any(BRAND.search(a) for a in answers):
        return "kimlik"
    if any(looks_folded(a) for a in answers):
        return "bozuk_turkce"
    if unasked_correction(messages):
        return "duzeltme"
    if sum(len(m["content"]) for m in messages) > 20000:  # asil sinir sft.py'de token ile
        return "uzun"
    return None


def load_identity() -> list[list[dict]]:
    p = paths.CONFIG_DIR / "identity.jsonl"
    if not p.exists():
        return []
    convs = []
    for r in read_jsonl(p):
        msgs = normalize(r["messages"]) if "messages" in r else normalize(pair(r["soru"], r["cevap"]))
        if msgs:
            convs.append(msgs)
    return convs


def identity_forms(msgs: list[dict]) -> list[list[dict]]:
    """Kimlik sorusunun mekanik bicimleri: buyuk harfle baslayan ve soru isaretli hali, kelimeler ayni.
    Ornekler "sen kimsin" diye yazildi; kullanicilar cogu zaman "Sen kimsin?" yazar."""
    def cap(s: str) -> str:
        return {"i": "İ", "ı": "I"}.get(s[:1], s[:1].upper()) + s[1:]

    def ask(s: str) -> str:
        return s if s.endswith(("?", ".", "!")) else s + "?"

    out: list[list[dict]] = []
    for f in (lambda s: s, cap, ask, lambda s: ask(cap(s))):
        form = [{**m, "content": f(m["content"])} if m["role"] == "user" else m for m in msgs]
        if form not in out:
            out.append(form)
    return out


# --------------------------------------------------------------------- duzelt gorevi
# Kullanici bozuk yazilmis bir metin verir ("Düzelt: ..."), asistan ozgun metni yazar. Ozgun metin egitim
# Vikipedi'sinden (wiki.bin) gelir, bozma kurallarla yapilir. val.bin (onarici olcumu) hic okunmaz.
DUZELT_COUNT = 12_000
DUZELT_SEED = 7
DUZELT_SAME = 0.05  # dogru metin aynen geri gelir: model gereksiz duzeltme yapmamayi da ogrenir
LEX_MIN = 100  # "okulda -> okul da" ayirmasinda kok sozlukte en az bu kadar gecmeli
WINDOW = 8192  # wiki.bin'den bir seferde okunan token
TEMPLATES = ("Düzelt: {}",) * 8 + ("Düzelt:\n{}",) * 2 + (
    "Bu metni düzelt: {}", "Şunu düzelt: {}", "Yazım hatalarını düzelt: {}", "Türkçe karakterleri ve yazımı düzelt:\n{}")

# (dogru, sik yapilan yanlis). Dogru bicimle baslayan cekimli kelimeler de bozulur (herkesin -> herkezin).
MISSPELL = (
    ("herkes", "herkez"), ("yalnız", "yanlız"), ("yanlış", "yalnış"), ("bir şey", "birşey"), ("her şey", "herşey"),
    ("hiçbir", "hiç bir"), ("birkaç", "bir kaç"), ("birçok", "bir çok"), ("birçoğ", "bir çoğ"), ("pek çok", "pekçok"),
    ("herhangi", "her hangi"), ("birbir", "bir bir"), ("her bir", "herbir"), ("birtakım", "bir takım"),
    ("yüzyıl", "yüz yıl"), ("her zaman", "herzaman"), ("hoş geldin", "hoşgeldin"), ("hoşça kal", "hoşçakal"),
    ("orijinal", "orjinal"), ("şoför", "şöför"), ("antrenman", "antreman"), ("antrenör", "antranör"),
    ("sürpriz", "süpriz"), ("tıraş", "traş"), ("kılavuz", "klavuz"), ("laboratuvar", "labaratuvar"),
    ("unvan", "ünvan"), ("eczane", "eczahane"), ("aşçı", "ahçı"), ("egzoz", "egzos"), ("entelektüel", "entellektüel"),
    ("eşofman", "eşortman"), ("doküman", "döküman"), ("pantolon", "pantalon"), ("çikolata", "çukulata"),
    ("tasarruf", "tasaruf"), ("dinozor", "dinazor"), ("psikolo", "pisikolo"), ("motosiklet", "motorsiklet"),
    ("şarj", "şarz"), ("kurdele", "kurdela"),
)
# Sadece tam kelime olarak bozulanlar (makineler -> makinaler degil, makinalar).
MISSPELL_WORD = (
    ("ya da", "yada"), ("veya", "ve ya"), ("tabii", "tabi"), ("maalesef", "malesef"), ("hakikaten", "hakkaten"),
    ("çünkü", "çünki"), ("art arda", "ard arda"), ("birdenbire", "birden bire"), ("bir an önce", "biran önce"),
    ("makine", "makina"), ("makineler", "makinalar"), ("makinesi", "makinası"), ("makinenin", "makinanın"),
)

TR_LETTERS = frozenset("çÇğĞıİöÖşŞüÜ")
ALLOWED = frozenset(map(chr, range(32, 127))) | TR_LETTERS | frozenset("âÂîÎûÛ’‘“”–—…«»")
# Baslik, liste, tablo, kaynak isareti, adres ve bosluk hatasi olan satirlar duz yazi sayilmaz.
BAD_PROSE = re.compile(r"^(?:[#>|*•-]|\d+[.)] )|[\[\]{}|<>=@#_\\/~^`*]|https?:|www\.|\(\s|\s[,.;:!?)]|\.\.")
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[\"“(0-9A-ZÇĞİÖŞÜ])")
NO_SPLIT = re.compile(r"(?:^|[\s(])(?:\d+|[A-ZÇĞİÖŞÜ](?:\.[A-ZÇĞİÖŞÜ])?|Dr|Prof|Doç|Yrd|Av|St|Sn|No|vb|vs|bkz|yy|"
                      r"Org|Gen|Alb|Mr|Jr|Ltd|örn)\.$")  # "2. Dünya", "M.Ö.", "C. Brandenstein": cumle bitmez
CONJ = re.compile(r"(?<=[^\W\d_]) (de|da|ki)(?!\w)")  # baglac: ben de -> bende
QUESTION = re.compile(r"(?<=[^\W\d_]) (m[iıuü](?:y[iıuü]m|s[iıuü]n[iıuü]z|s[iıuü]n|y[iıuü]z|yd[iıuü]|ym[iıuü]ş|"
                      r"d[iıuü]r)?)(?!\w)")  # soru eki: geliyor musun -> geliyormusun
LOCATIVE = re.compile(r"(?<![\w'’])([^\W\d_]{3,})(de|da)(?![\w'’])")  # bulunma eki: okulda -> okul da
KI_SUFFIX = re.compile(r"(?<=[^\W\d_'’](?:de|da|te|ta))ki(?!\w)")  # ilgi eki: evdeki -> evde ki
PUNCT = re.compile(r"[;:!?…\"“”«»()]|[.,](?!\d)|(?<!\d)[.,]")  # 18,70 ve 73.600 gibi sayilar kalir
DASH = re.compile(r"\s[–—-]\s")
SPAN_BAD = re.compile(r"[.!?] [a-zçğıöşü]|[a-zçğıöşü][A-ZÇĞİÖŞÜ]")  # kucuk harfle cumle, yapisik kelime


def tr_upper(ch: str) -> str:
    return {"i": "İ", "ı": "I"}.get(ch, ch.upper())


def tr_lower(text: str) -> str:
    return text.replace("I", "ı").replace("İ", "i").lower()


def _rule(right: str, wrong: str, whole: bool) -> tuple[re.Pattern, str]:
    head = f"[{right[0]}{tr_upper(right[0])}]"
    return re.compile(rf"(?<!\w){head}{re.escape(right[1:])}" + (r"(?!\w)" if whole else "")), wrong


MISSPELL_RULES = [_rule(r, w, False) for r, w in MISSPELL] + [_rule(r, w, True) for r, w in MISSPELL_WORD]


def apply_misspell(text: str, rng: random.Random, p: float = 0.8) -> str:
    for pat, wrong in MISSPELL_RULES:
        text = pat.sub(lambda m, w=wrong: (tr_upper(w[0]) + w[1:] if m.group()[0].isupper() else w)
                       if rng.random() < p else m.group(), text)
    return text


def apply_spacing(text: str, rng: random.Random, lexset: frozenset | set, p: float = 0.6) -> str:
    """de/da/ki/mi yanlis ayrilir ya da birlestirilir. Once baglaclar birlesir, sonra ekler ayrilir."""
    text = CONJ.sub(lambda m: m.group(1) if rng.random() < p else m.group(), text)
    text = QUESTION.sub(lambda m: m.group(1) if rng.random() < p else m.group(), text)
    budget = [1]  # metin basina en fazla bir "okul da": yoksa "yilin da" gibi sik kaliplar baskin olur

    def split(m: re.Match) -> str:
        if budget[0] and tr_lower(m.group(1)) in lexset and rng.random() < p:
            budget[0] -= 1
            return f"{m.group(1)} {m.group(2)}"
        return m.group()

    text = LOCATIVE.sub(split, text)
    return KI_SUFFIX.sub(lambda m: " ki" if rng.random() < p else "ki", text)


def strip_punct(text: str) -> str:
    return PUNCT.sub("", DASH.sub(" ", text))


def corrupt(text: str, rng: random.Random, lexset: frozenset | set = frozenset()) -> tuple[str, bool, bool]:
    """(bozuk metin, Turkce harfler silindi mi, kucuk harfe cevrildi mi). Bozuk metin ozgunden hep farkli."""
    out = text
    if rng.random() < 0.6:
        out = apply_misspell(out, rng)
    if rng.random() < 0.6:
        out = apply_spacing(out, rng, lexset)
    lowered = rng.random() < 0.35
    if lowered:
        out = tr_lower(out)  # once kucult: I -> ı, sonra katlaninca i
    r = rng.random()
    folded = r < 0.55
    if r < 0.45:
        out = fold(out)
    elif folded:  # telefonda yarim yamalak: kelimelerin yarisi
        out = " ".join(fold(w) if rng.random() < 0.5 else w for w in out.split(" "))
    if rng.random() < 0.25:
        out = strip_punct(out)
    if rng.random() < 0.35:
        out = out.replace("'", "").replace("’", "")
    out = " ".join(out.split())
    if out == text:  # hicbir kural tutmadi
        out, folded = fold(text), True
    return out, folded, lowered


def is_prose(line: str) -> bool:
    return len(line) >= 30 and line[-1] in ".!?" and not BAD_PROSE.search(line) and all(c in ALLOWED for c in line)


def is_span(s: str) -> bool:
    return (30 <= len(s) <= 700 and (s[0].isupper() or s[0].isdigit()) and s[-1] in ".!?" and not SPAN_BAD.search(s)
            and sum(c in TR_LETTERS for c in s) >= 2 and sum(c.isdigit() for c in s) <= len(s) // 10
            and s.count("(") == s.count(")") and s.count('"') % 2 == 0 and s.count("“") == s.count("”"))


def sentences(line: str) -> list[str]:
    out: list[str] = []
    for part in SENT_SPLIT.split(line):
        if out and NO_SPLIT.search(out[-1]):
            out[-1] += " " + part
        else:
            out.append(part)
    return out


def sample_span(arr: np.ndarray, tok, rng: random.Random) -> str | None:
    """Rastgele bir maddenin duz yazi satirindan 1-4 cumlelik parca."""
    s = rng.randrange(max(1, len(arr) - WINDOW))
    w = np.asarray(arr[s : s + WINDOW])
    starts = np.flatnonzero(w == tok.bos_id)
    if not len(starts):
        return None
    lines = tok.decode(w[starts[0] + 1 : starts[1] if len(starts) > 1 else len(w)].tolist()).split("\n")
    if len(starts) == 1:
        lines = lines[:-1]  # pencerenin sonunda yarim kalan satir
    prose = [x for x in (" ".join(line.split()) for line in lines) if is_prose(x)]
    if not prose:
        return None
    sents = sentences(rng.choice(prose))
    k = min(len(sents), rng.choices((1, 2, 3, 4), (4, 3, 2, 1))[0])
    i = rng.randrange(len(sents) - k + 1)
    span = " ".join(sents[i : i + k])
    return span if is_span(span) else None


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


def duzelt_pairs(n: int = DUZELT_COUNT, seed: int = DUZELT_SEED, bin_path: Path | None = None,
                 tok=None, lexset: frozenset | set | None = None) -> list[list[dict]]:
    from .tokenizer import TigoTokenizer

    if bin_path is None:
        from .train import committed_tokens

        bin_path, n_tok = paths.PRETRAIN_DIR / "wiki.bin", committed_tokens().get("wiki.bin", 0)
    else:
        n_tok = bin_path.stat().st_size // 2
    if n_tok <= 0:
        print("duzelt: wiki.bin yok, atlandi", flush=True)
        return []
    tok = tok or TigoTokenizer(paths.TOKENIZER_PATH)
    lexset = load_lexset() if lexset is None else lexset
    arr = np.memmap(bin_path, dtype=np.uint16, mode="r", shape=(n_tok,))
    rng = random.Random(seed)
    convs: list[list[dict]] = []
    seen: set[str] = set()
    for _ in range(n * 20):
        if len(convs) >= n:
            break
        text = sample_span(arr, tok, rng)
        if text is None or text in seen:
            continue
        seen.add(text)
        bad, folded, lowered = (text, False, False) if rng.random() < DUZELT_SAME else corrupt(text, rng, lexset)
        tpl = rng.choice(TEMPLATES)
        if folded and rng.random() < 0.6:
            tpl = fold(tpl)
        if lowered:
            tpl = tr_lower(tpl)
        convs.append(pair(tpl.format(bad), text))
    return convs


# --------------------------------------------------------------------- ozensiz kullanici
TYPO_FRAC = 0.15  # sohbetlerin bu kadarinda kullanici mesajlari ozensiz yazilir, cevap aynen kalir
TYPO_SKIP = frozenset({"duzelt", "wikirag"})  # duzelt girdisi zaten bozuk; wikirag'da uzun Vikipedi baglami var
NOT_TYPABLE = re.compile(r"\n|```|[{}<>=\\]")  # cok satirli metin ya da kod: noktalama silmek anlami bozar


def sloppy(messages: list[dict], rng: random.Random, lexset: frozenset | set = frozenset()) -> list[dict] | None:
    """Kullanici mesajlari telefonda ozensiz yazilmis gibi bozulur (Turkce harfsiz, kucuk harf, yazim ve bosluk
    hatasi; corrupt ile ayni kurallar), cevaplar aynen kalir: model boyle soruyu da cevaplamayi ogrenir."""
    if any(m["role"] == "user" and NOT_TYPABLE.search(m["content"]) for m in messages):
        return None
    return [{"role": "user", "content": corrupt(m["content"], rng, lexset)[0]} if m["role"] == "user" else m
            for m in messages]


def build(seed: int = 1337) -> dict:
    rng = random.Random(seed)
    seen: set[str] = set()
    stats: Counter = Counter()
    by_source: dict[str, list] = {}
    for name in SOURCES:
        rows = []
        for raw in load_source(name):
            msgs = normalize(raw)
            if msgs is None:
                stats[f"{name}:format"] += 1
                continue
            reason = reject_reason(msgs)
            if reason:
                stats[f"{name}:{reason}"] += 1
                continue
            full = "\x00".join(m["content"].lower() for m in msgs)
            key = hashlib.blake2b(full.encode(), digest_size=8).hexdigest()
            if key in seen:
                stats[f"{name}:tekrar"] += 1
                continue
            seen.add(key)
            rows.append(msgs)
        if name == "atlas" and len(rows) > ATLAS_MAX:
            rng.shuffle(rows)
            rows = rows[:ATLAS_MAX]
        by_source[name] = rows
        print(f"{name}: {len(rows):,} sohbet", flush=True)
    identity = load_identity()
    forms = [form for msgs in identity for form in identity_forms(msgs)]
    by_source["kimlik"] = forms * IDENTITY_REPEAT
    print(f"kimlik: {len(identity)} ornek, {len(forms)} bicim x{IDENTITY_REPEAT}", flush=True)

    typo_rng, lexset, typos = random.Random(seed + 1), load_lexset(), Counter()
    train, val = [], []
    for name, rows in by_source.items():
        for msgs in rows:
            rec = {"messages": msgs, "kaynak": name}
            if name not in TYPO_SKIP and typo_rng.random() < TYPO_FRAC:
                bad = sloppy(msgs, typo_rng, lexset)
                if bad:
                    rec = {"messages": bad, "kaynak": name, "ozensiz": True}
                    typos[name] += 1
            (val if name != "kimlik" and rng.random() < VAL_FRAC else train).append(rec)
    rng.shuffle(train)
    paths.SFT_DIR.mkdir(parents=True, exist_ok=True)
    for fname, rows in (("train.jsonl", train), ("val.jsonl", val)):
        with open(paths.SFT_DIR / fname, "w", encoding="utf-8") as f:
            for rec in rows:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    summary = {"train": len(train), "val": len(val), "kaynaklar": {k: len(v) for k, v in by_source.items()},
               "atilan": dict(stats), "ozensiz_kullanici": dict(typos)}
    (paths.SFT_DIR / "stats.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    write_licenses(summary["kaynaklar"])
    print(f"Toplam: egitim {len(train):,}, dogrulama {len(val):,} | atilan: {dict(stats)}"
          f" | ozensiz kullanici: {sum(typos.values()):,}", flush=True)
    return summary


def write_licenses(counts: dict) -> None:
    lines = ["# Veri lisanslari", "", "Otomatik uretilir (python -m tigoai.sft_data).", "",
             "## On egitim", "",
             "- epfml/FineWeb2-HQ (tur_Latn): ODC-By 1.0 (FineWeb-2 uzerinden)",
             "- HuggingFaceFW/finewiki (trwiki): CC BY-SA 4.0 (Vikipedi)", "",
             "## Sohbet (SFT)", ""]
    for name, (repo, fn, lic, note) in SOURCES.items():
        lines.append(f"- {repo} ({fn}): {lic}, {note}; kullanilan: {counts.get(name, 0):,}")
    lines.append(f"- config/identity.jsonl: kullanicinin yazdigi kimlik ornekleri; kullanilan: {counts.get('kimlik', 0):,}")
    (paths.DATA_DIR / "LISANSLAR.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    build()
