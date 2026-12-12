import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from tigoai import data_prep
from tigoai.data_prep import Progress, clean, mask_pii, process_file, tc_valid
from tigoai.dataset import PretrainData, open_tokens
from tigoai.tokenizer import TigoTokenizer, train_tokenizer

DOCS = [f"Belge {i}: Ankara'da hava bugün güneşli, İstanbul'da yağmurlu. " * 5 for i in range(40)]


@pytest.fixture(scope="module")
def tok(tmp_path_factory):
    path = tmp_path_factory.mktemp("tok") / "tokenizer.json"
    train_tokenizer(DOCS, vocab_size=300, out_path=path, show_progress=False)
    return TigoTokenizer(path)


def write_parquet(path, texts):
    pq.write_table(pa.table({"text": texts, "id": list(range(len(texts)))}), path)
    return path


def test_process_file_writes_tokens_dedups_and_releases_file(tok, tmp_path, monkeypatch):
    monkeypatch.setattr(data_prep, "VAL_EVERY", 4)
    out = tmp_path / "pretrain"
    out.mkdir()
    prog = Progress(out)
    local = write_parquet(tmp_path / "a.parquet", DOCS + DOCS[:5] + ["kısa"])
    n = process_file(local, "repo/a", "fineweb.bin", tok, prog)
    local.unlink()  # dosya kapali olmali (Windows)
    d = prog.data
    assert d["docs"] == 40 and d["dupes"] == 5 and d["short"] == 1
    assert d["tokens"]["fineweb.bin"] == n and d["tokens"]["val.bin"] > 0
    assert (out / "fineweb.bin").stat().st_size == 2 * n
    arr = open_tokens(out / "fineweb.bin")
    assert arr[0] == tok.bos_id and int((arr == tok.bos_id).sum()) + int((open_tokens(out / "val.bin") == tok.bos_id).sum()) == 40
    # Vikipedi dogrulamaya hic belge vermez
    wiki = write_parquet(tmp_path / "w.parquet", [t.replace("Belge", "Madde") for t in DOCS])
    process_file(wiki, "repo/w", "wiki.bin", tok, prog)
    assert prog.data["tokens"]["val.bin"] == d["tokens"]["val.bin"]
    assert Progress(out).data["done"] == ["repo/a", "repo/w"]


def test_process_file_rolls_back_on_bad_file(tok, tmp_path):
    out = tmp_path / "pretrain"
    out.mkdir()
    prog = Progress(out)
    bad = tmp_path / "bad.parquet"
    bad.write_bytes(b"PAR1" + b"\0" * 100)
    with pytest.raises((OSError, ValueError)):
        process_file(bad, "repo/bad", "fineweb.bin", tok, prog)
    bad.unlink()  # hata sonrasi da silinebilmeli
    assert prog.data["done"] == [] and (out / "fineweb.bin").stat().st_size == 0


def test_open_tokens_caps_length(tmp_path):
    np.arange(100, dtype=np.uint16).tofile(tmp_path / "x.bin")
    assert len(open_tokens(tmp_path / "x.bin", 40)) == 40
    assert len(open_tokens(tmp_path / "x.bin")) == 100


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Mail: ali.veli+x@ornek.com.tr adresine", "Mail: [e-posta] adresine"),
        ("Ara: 0532 123 45 67 hemen", "Ara: [telefon] hemen"),
        ("Tel (0212) 555 12 34.", "Tel [telefon]."),
        ("+90 532 1234567 numarası", "[telefon] numarası"),
        ("IBAN TR33 0006 1005 1978 6457 8413 26 hesabı", "IBAN [IBAN] hesabı"),
        ("TC 10000000146 kimlik", "TC [TC kimlik no] kimlik"),
        ("Nüfus 12345678901 kişi", "Nüfus 12345678901 kişi"),  # gecersiz TC: dokunulmaz
        ("1923 yılında 81 il ve 3,14 sayısı", "1923 yılında 81 il ve 3,14 sayısı"),
    ],
)
def test_mask_pii(text, expected):
    assert mask_pii(text) == expected


def test_tc_checksum():
    assert tc_valid("10000000146")
    assert not tc_valid("10000000147")


def test_clean_drops_short():
    assert clean("kısa") is None
    assert clean("  " + "a" * 250 + "  ") == "a" * 250


def test_pretrain_data_covers_each_window_once(tmp_path):
    seq = 8
    a = np.arange(0, 8 * 10 + 1, dtype=np.uint16)  # 10 pencere
    b = np.arange(1000, 1000 + 8 * 3 + 1, dtype=np.uint16)  # 3 pencere, 2 tur
    a.tofile(tmp_path / "a.bin")
    b.tofile(tmp_path / "b.bin")
    d = PretrainData([(tmp_path / "a.bin", 1), (tmp_path / "b.bin", 2)], seq, micro_batch=2, grad_accum=2)
    assert d.total == 16
    starts = [int(d.window(g)[0]) for g in range(16)]
    assert sorted(s for s in starts if s < 1000) == list(range(0, 80, 8))
    assert sorted(s for s in starts if s >= 1000) == sorted(list(range(1000, 1024, 8)) * 2)
    x, y, n = d.batch(step=1, micro=1)
    assert x.shape == (2, seq) and n == 2 * seq
    assert np.array_equal(x[:, 1:].numpy(), y[:, :-1].numpy())
    x2, _, _ = d.batch(step=1, micro=1)
    assert np.array_equal(x.numpy(), x2.numpy())  # durumsuz: ayni adim ayni veri
