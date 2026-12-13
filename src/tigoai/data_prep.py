"""On egitim verisi: Hugging Face'ten indir -> temizle -> tokenizer -> .bin

Her parquet dosyasi tam indirilir (hf_xet; kesilirse kaldigi yerden devam eder), yerelde
sadece metin sutunu okunur, sonra ham dosya silinir. Bir sonraki dosya arka planda onden
iner. Bir indirme uzun sure bitmezse surec kendini yeniden baslatir (ilerleme kaybolmaz).

Komutlar:
    python -m tigoai.data_prep tokenizer
    python -m tigoai.data_prep tokenize --tokens 6B
    python -m tigoai.data_prep hepsi --tokens 6B
    python -m tigoai.data_prep durum
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from contextlib import closing
import time
import traceback
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.utils import disable_progress_bars

from . import paths
from .tokenizer import TigoTokenizer, train_tokenizer
from .train import parse_tokens

FINEWEB = ("epfml/FineWeb2-HQ", "tur_Latn")  # ODC-By
WIKI = ("HuggingFaceFW/finewiki", "data/trwiki")  # CC BY-SA
MIN_CHARS = 200
VAL_EVERY = 500  # FineWeb belgesinin ozeti 500'e bolunebiliyorsa dogrulamaya gider
VAL_MAX_TOKENS = 3_000_000
MIN_FREE_GB = 12.0
FILE_GB = 1.5  # bir ham parquet dosyasi en fazla bu kadar yer tutar
STALL_SEC = 30 * 60  # bir dosya bu surede inmezse surec yeniden baslar
EXIT_STALL = 3
MAX_RESTARTS = 20
DEFAULT_TOKENS = "6B"  # FineWeb2-HQ Turkce ~5.3B: pratikte butun dosyalar
LOCK = "hazirlaniyor.lock"

PII = re.compile(
    r"(?P<email>[\w.+-]+@[\w-]+(?:\.[\w-]+)+)"
    r"|(?P<iban>\bTR\d{2} ?(?:\d{4} ?){5}\d{2}\b)"
    r"|(?P<phone>(?<!\d)(?:\+90[ .-]?|0090[ .-]?)?\(?0?[2-5]\d{2}\)?[ .-]?\d{3}[ .-]?\d{2}[ .-]?\d{2}(?!\d))"
    r"|(?P<tc>(?<!\d)[1-9]\d{10}(?!\d))"
)
MASKS = {"email": "[e-posta]", "iban": "[IBAN]", "phone": "[telefon]", "tc": "[TC kimlik no]"}


def tc_valid(s: str) -> bool:
    d = [int(c) for c in s]
    if len(d) != 11 or d[0] == 0:
        return False
    d10 = ((d[0] + d[2] + d[4] + d[6] + d[8]) * 7 - (d[1] + d[3] + d[5] + d[7])) % 10
    return d10 == d[9] and sum(d[:10]) % 10 == d[10]


def _mask(m: re.Match) -> str:
    if m.lastgroup == "tc" and not tc_valid(m.group()):
        return m.group()
    return MASKS[m.lastgroup]


def mask_pii(text: str) -> str:
    return PII.sub(_mask, text)


def hash64(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8", "ignore"), digest_size=8).digest(), "little")


def clean(text: str | None) -> str | None:
    if not text:
        return None
    text = text.strip()
    if len(text) < MIN_CHARS:
        return None
    return text


def list_files(repo: str, prefix: str) -> list[str]:
    items = HfApi().list_repo_tree(repo, path_in_repo=prefix, repo_type="dataset", recursive=True)
    return sorted(i.path for i in items if getattr(i, "path", "").endswith(".parquet"))


def fetch(repo: str, path: str, tries: int = 5) -> Path:
    """Dosyayi data/raw altina tam indirir; ag hatasinda bekleyip tekrar dener."""
    local_dir = paths.RAW_DIR / repo.replace("/", "__")
    for attempt in range(1, tries + 1):
        try:
            return Path(hf_hub_download(repo, path, repo_type="dataset", local_dir=local_dir))
        except Exception as e:  # ag ve sunucu hatalari cok cesitli
            if attempt == tries:
                raise
            print(f"  {path}: indirme hatasi ({type(e).__name__}: {e}); deneme {attempt}/{tries}", flush=True)
            time.sleep(20 * attempt)
    raise AssertionError("ulasilamaz")


def iter_batches(local: Path, columns: list[str], rows: int = 2000):
    """Yerel parquet dosyasindan sadece istenen sutunlari parca parca okur."""
    with open(local, "rb") as f:
        for b in pq.ParquetFile(f).iter_batches(batch_size=rows, columns=columns):
            yield {c: b.column(c).to_pylist() for c in columns}


# --------------------------------------------------------------------- tokenizer
def tokenizer_sample(max_chars_fw: int = 600_000_000, max_chars_wiki: int = 250_000_000):
    budget = {"fw": max_chars_fw, "wiki": max_chars_wiki}
    plan = [("wiki", WIKI, list_files(*WIKI)[:1]), ("fw", FINEWEB, list_files(*FINEWEB)[:3])]
    for key, (repo, _), files in plan:
        for path in files:
            for b in iter_batches(fetch(repo, path), ["text"]):
                texts = [mask_pii(t) for t in map(clean, b["text"]) if t]
                yield texts
                budget[key] -= sum(map(len, texts))
                if budget[key] <= 0:
                    break
            if budget[key] <= 0:
                break


def cmd_tokenizer(vocab_size: int = 32768) -> None:
    t = time.time()
    disable_progress_bars()
    print("Tokenizer egitiliyor (Vikipedi + FineWeb2-HQ ornegi)...", flush=True)
    tok = train_tokenizer(tokenizer_sample(), vocab_size=vocab_size, out_path=paths.TOKENIZER_PATH)
    files = list_files(*FINEWEB)
    n_tok = n_words = 0
    for b in iter_batches(fetch(FINEWEB[0], files[3]), ["text"], rows=500):  # egitimde kullanilmayan dosya
        texts = [t for t in map(clean, b["text"]) if t]
        n_tok += sum(map(len, tok.encode_batch(texts)))
        n_words += sum(len(t.split()) for t in texts)
        break
    print(f"Tokenizer hazir: {paths.TOKENIZER_PATH} | sozluk {tok.vocab_size} | "
          f"{n_tok / max(1, n_words):.2f} token/kelime | {time.time() - t:.0f} sn", flush=True)


# --------------------------------------------------------------------- tokenize
class Progress:
    def __init__(self, folder: Path):
        self.folder = folder
        self.path = folder / "progress.json"
        self.seen_path = folder / "seen.npy"
        self.data = {"done": [], "sizes": {}, "tokens": {}, "docs": 0, "short": 0, "dupes": 0}
        self.seen: set[int] = set()
        if self.path.exists():
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
            if self.seen_path.exists():
                self.seen = set(np.load(self.seen_path).tolist())

    def save(self) -> None:
        np.save(self.seen_path, np.fromiter(self.seen, dtype=np.uint64, count=len(self.seen)))
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=1), encoding="utf-8")
        os.replace(tmp, self.path)

    def rollback_files(self) -> None:
        """Yarida kalan dosyanin eklerini sil: .bin'leri son kayitli boyuta kirp."""
        for name in ("wiki.bin", "fineweb.bin", "val.bin"):
            size = self.data["sizes"].get(name, 0)
            p = self.folder / name
            if p.exists() and p.stat().st_size > size:
                with open(p, "r+b") as f:
                    f.truncate(size)


def process_file(local: Path, key: str, out_name: str, tok: TigoTokenizer, prog: Progress) -> int:
    folder = prog.folder
    new_hashes: list[int] = []
    added = {out_name: 0, "val.bin": 0}
    stats = {"docs": 0, "short": 0, "dupes": 0}
    bos = np.array([tok.bos_id], dtype=np.uint16)
    use_val = out_name == "fineweb.bin"  # dogrulama sadece ana dagilimdan (FineWeb)
    try:
        with open(folder / out_name, "ab") as f_train, open(folder / "val.bin", "ab") as f_val, \
                closing(iter_batches(local, ["text"])) as batches:  # hata olsa da dosya kapanir (silinebilsin)
            for b in batches:
                keep = []
                for raw in b["text"]:
                    t = clean(raw)
                    if t is None:
                        stats["short"] += 1
                        continue
                    h = hash64(t)
                    if h in prog.seen:
                        stats["dupes"] += 1
                        continue
                    prog.seen.add(h)
                    new_hashes.append(h)
                    keep.append((h, mask_pii(t)))
                train_parts, val_parts = [], []
                for (h, _), ids in zip(keep, tok.encode_batch([t for _, t in keep])):
                    arr = np.concatenate([bos, np.asarray(ids, dtype=np.uint16)])
                    val_now = prog.data["tokens"].get("val.bin", 0) + added["val.bin"]
                    if use_val and h % VAL_EVERY == 0 and val_now < VAL_MAX_TOKENS:
                        val_parts.append(arr)
                        added["val.bin"] += len(arr)
                    else:
                        train_parts.append(arr)
                        added[out_name] += len(arr)
                if train_parts:
                    np.concatenate(train_parts).tofile(f_train)
                if val_parts:
                    np.concatenate(val_parts).tofile(f_val)
                stats["docs"] += len(keep)
    except BaseException:
        prog.seen.difference_update(new_hashes)
        prog.rollback_files()
        raise
    d = prog.data
    for name, n in added.items():
        d["tokens"][name] = d["tokens"].get(name, 0) + n
    for name in (out_name, "val.bin"):
        d["sizes"][name] = (folder / name).stat().st_size
    for k, v in stats.items():
        d[k] += v
    d["done"].append(key)
    prog.save()
    return added[out_name]


def job_list() -> list[tuple[str, str, str]]:
    """(repo, dosya, cikti) listesi; yeniden baslatmalarda ag sorgusu olmasin diye saklanir."""
    cache = paths.PRETRAIN_DIR / "files.json"
    if cache.exists():
        return [tuple(j) for j in json.loads(cache.read_text(encoding="utf-8"))]
    jobs = [(WIKI[0], p, "wiki.bin") for p in list_files(*WIKI)]
    jobs += [(FINEWEB[0], p, "fineweb.bin") for p in list_files(*FINEWEB)]
    cache.write_text(json.dumps(jobs), encoding="utf-8")
    return jobs


def _wait(fut: Future, path: str) -> Path:
    try:
        return fut.result(timeout=STALL_SEC)
    except FutureTimeout:
        print(f"  {path}: {STALL_SEC // 60} dakikadir inmedi; surec yeniden baslatiliyor.", flush=True)
        os._exit(EXIT_STALL)  # takili indirme is parcacigi durdurulamaz: sureci bitir


def cmd_tokenize(target_tokens: int) -> None:
    if not paths.TOKENIZER_PATH.exists():
        raise SystemExit("Once tokenizer egit: python -m tigoai.data_prep tokenizer")
    from .trainer import keep_awake

    keep_awake(True)  # indirme surerken bilgisayar uykuya gecmesin (surec bitince kalkar)
    disable_progress_bars()
    tok = TigoTokenizer(paths.TOKENIZER_PATH)
    folder = paths.PRETRAIN_DIR
    folder.mkdir(parents=True, exist_ok=True)
    prog = Progress(folder)
    prog.rollback_files()
    jobs = [j for j in job_list() if f"{j[0]}/{j[1]}" not in prog.data["done"]]

    def enough() -> bool:
        return prog.data["tokens"].get("fineweb.bin", 0) >= target_tokens

    def room() -> bool:
        return paths.free_gb() >= MIN_FREE_GB + FILE_GB

    pool = ThreadPoolExecutor(max_workers=1)
    pending: Future | None = None
    for i, (repo, path, out_name) in enumerate(jobs):
        if out_name == "fineweb.bin" and enough():
            break
        if pending is None:
            if not room():
                print(f"DURDU: diskte {paths.free_gb():.1f} GB bos kaldi (en az {MIN_FREE_GB + FILE_GB:.1f} GB "
                      f"gerekli).", flush=True)
                break
            pending = pool.submit(fetch, repo, path)
        t = time.time()
        local = _wait(pending, path)
        nxt = jobs[i + 1] if i + 1 < len(jobs) else None
        pending = pool.submit(fetch, nxt[0], nxt[1]) if nxt and room() else None  # isleme sirasinda insin
        key = f"{repo}/{path}"
        try:
            n = process_file(local, key, out_name, tok, prog)
        except (OSError, ValueError) as e:  # bozuk indirme: sil, bir kez yeniden indir
            print(f"  {path}: okunamadi ({type(e).__name__}: {e}); yeniden indiriliyor", flush=True)
            local.unlink(missing_ok=True)
            local = fetch(repo, path)
            n = process_file(local, key, out_name, tok, prog)
        local.unlink(missing_ok=True)
        tk = prog.data["tokens"]
        print(f"{key}: +{n / 1e6:.0f}M token ({time.time() - t:.0f} sn) | fineweb {tk.get('fineweb.bin', 0) / 1e9:.2f}B, "
              f"wiki {tk.get('wiki.bin', 0) / 1e6:.0f}M, val {tk.get('val.bin', 0) / 1e6:.1f}M | "
              f"bos disk {paths.free_gb():.1f} GB", flush=True)
    if pending is not None:  # gerek kalmayan on indirme
        try:
            _wait(pending, "on indirme").unlink(missing_ok=True)
        except Exception:
            pass
    pool.shutdown(wait=False)
    cmd_status()


def pid_alive(pid: int) -> bool:
    if sys.platform == "win32":  # os.kill(pid, 0) Windows'ta sureci oldurur: kullanma
        import ctypes

        k = ctypes.windll.kernel32
        h = k.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = k.GetExitCodeProcess(h, ctypes.byref(code))
        k.CloseHandle(h)
        return bool(ok) and code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def lock_pid() -> int | None:
    """Calisan veri hazirlama surecinin numarasi (yoksa None)."""
    try:
        pid = int((paths.PRETRAIN_DIR / LOCK).read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None
    return pid if pid_alive(pid) else None


def fineweb_tokens() -> int:
    p = paths.PRETRAIN_DIR / "progress.json"
    return json.loads(p.read_text(encoding="utf-8"))["tokens"].get("fineweb.bin", 0) if p.exists() else 0


def is_complete(target_tokens: int) -> bool:
    """Hedefe ulasildi ya da butun dosyalar islendi."""
    p, files = paths.PRETRAIN_DIR / "progress.json", paths.PRETRAIN_DIR / "files.json"
    if fineweb_tokens() >= target_tokens:
        return True
    if not (p.exists() and files.exists()):
        return False
    done = json.loads(p.read_text(encoding="utf-8"))["done"]
    return len(done) >= len(json.loads(files.read_text(encoding="utf-8")))


def tokenize_with_restarts(tokens: str) -> None:
    """Asil isi alt surecte yurutur; indirme takilirsa (cikis kodu 3) yeniden baslatir."""
    other = lock_pid()
    if other is not None:
        raise SystemExit(f"Veri hazirlama zaten calisiyor (surec {other}).")
    lock = paths.PRETRAIN_DIR / LOCK
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text(str(os.getpid()), encoding="utf-8")
    try:
        for i in range(MAX_RESTARTS + 1):
            r = subprocess.run([sys.executable, "-m", "tigoai.data_prep", "_tokenize", "--tokens", tokens])
            if r.returncode != EXIT_STALL:
                if r.returncode:
                    raise SystemExit(r.returncode)
                return
            print(f"Yeniden baslatma {i + 1}/{MAX_RESTARTS}", flush=True)
        raise SystemExit("Indirme surekli takiliyor; ag baglantisini kontrol edip tekrar calistir.")
    finally:
        lock.unlink(missing_ok=True)


def cmd_status() -> None:
    p = paths.PRETRAIN_DIR / "progress.json"
    if not p.exists():
        print("Henuz veri yok.")
        return
    d = json.loads(p.read_text(encoding="utf-8"))
    tk = d["tokens"]
    print(f"Dosya: {len(d['done'])} | belge {d['docs']:,} (kisa {d['short']:,}, tekrar {d['dupes']:,}) | "
          f"fineweb {tk.get('fineweb.bin', 0) / 1e9:.2f}B, wiki {tk.get('wiki.bin', 0) / 1e6:.0f}M, "
          f"val {tk.get('val.bin', 0) / 1e6:.1f}M token")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="TigoAI on egitim verisi")
    ap.add_argument("komut", choices=["tokenizer", "tokenize", "hepsi", "durum", "_tokenize"])
    ap.add_argument("--tokens", default=DEFAULT_TOKENS, help="FineWeb hedefi, or. 3.2B")
    ap.add_argument("--vocab", type=int, default=32768)
    args = ap.parse_args(argv)
    parse_tokens(args.tokens)  # gecersiz deger alt surece gitmeden hata versin
    if args.komut in ("tokenizer", "hepsi") and not (args.komut == "hepsi" and paths.TOKENIZER_PATH.exists()):
        cmd_tokenizer(args.vocab)
    if args.komut in ("tokenize", "hepsi"):
        tokenize_with_restarts(args.tokens)
    if args.komut == "_tokenize":
        code = 0
        try:
            cmd_tokenize(parse_tokens(args.tokens))
        except SystemExit as e:
            print(e, file=sys.stderr)
            code = 1
        except BaseException:
            traceback.print_exc()
            code = 1
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)  # takili on indirme is parcacigini beklemeden cik
    if args.komut == "durum":
        cmd_status()


if __name__ == "__main__":
    main()
