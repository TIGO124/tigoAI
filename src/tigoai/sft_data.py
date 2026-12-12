"""Sohbet (SFT) verisi: acik Turkce setleri indir -> ortak formata cevir -> filtrele.

Cikti: data/sft/train.jsonl, data/sft/val.jsonl  ({"messages": [...], "kaynak": ...})
Komut: python -m tigoai.sft_data
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from . import paths

RAW = paths.SFT_DIR / "raw"
ATLAS_MAX = 100_000
IDENTITY_REPEAT = 20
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
}

# Kendini baska bir yapay zeka/sirket olarak tanitan ornekler atilir.
BRAND = re.compile(
    r"open\s?ai|chat\s?gpt|\bgpt-?\d|gemini|\bbard\b|anthropic|claude|\bllama|\bqwen|mistral|deepseek|"
    r"magibu|cohere|copilot|google tarafından (?:geliştiril|eğitil|oluşturul)",
    re.IGNORECASE,
)
FOLD_SENSITIVE = re.compile(r"[ıİşŞğĞ]")
LETTER = re.compile(r"[^\W\d_]")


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


def reject_reason(messages: list[dict]) -> str | None:
    answers = [m["content"] for m in messages if m["role"] == "assistant"]
    if any(BRAND.search(a) for a in answers):
        return "kimlik"
    if any(looks_folded(a) for a in answers):
        return "bozuk_turkce"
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
    by_source["kimlik"] = identity * IDENTITY_REPEAT
    print(f"kimlik: {len(identity)} ornek x{IDENTITY_REPEAT}", flush=True)

    train, val = [], []
    for name, rows in by_source.items():
        for msgs in rows:
            rec = {"messages": msgs, "kaynak": name}
            (val if name != "kimlik" and rng.random() < VAL_FRAC else train).append(rec)
    rng.shuffle(train)
    paths.SFT_DIR.mkdir(parents=True, exist_ok=True)
    for fname, rows in (("train.jsonl", train), ("val.jsonl", val)):
        with open(paths.SFT_DIR / fname, "w", encoding="utf-8") as f:
            for rec in rows:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    summary = {"train": len(train), "val": len(val),
               "kaynaklar": {k: len(v) for k, v in by_source.items()}, "atilan": dict(stats)}
    (paths.SFT_DIR / "stats.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    write_licenses(summary["kaynaklar"])
    print(f"Toplam: egitim {len(train):,}, dogrulama {len(val):,} | atilan: {dict(stats)}", flush=True)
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
