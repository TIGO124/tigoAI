import random

import numpy as np
import pytest

from tigoai.dataset import PretrainData
from tigoai.sft import REPLAY_BLOCK, REPLAY_ROWS, SFTData, pack, tokenize_convs
from tigoai.sft_data import (apply_misspell, apply_spacing, corrupt, duzelt_pairs, identity_forms, is_prose,
                             looks_folded, normalize, reject_reason, sentences, sloppy, strip_punct, tr_lower)
from tigoai.tokenizer import TigoTokenizer, train_tokenizer

CORPUS = ["Merhaba, nasılsın? İyiyim, teşekkürler. Bugün hava güzel.", "Türkiye'nin başkenti Ankara'dır."] * 50


@pytest.fixture(scope="module")
def tok(tmp_path_factory):
    path = tmp_path_factory.mktemp("tok") / "tokenizer.json"
    train_tokenizer(CORPUS, vocab_size=300, out_path=path, show_progress=False)
    return TigoTokenizer(path)


def conv(u, a):
    return [{"role": "user", "content": u}, {"role": "assistant", "content": a}]


def test_targets_are_only_assistant(tok):
    items, dropped = tokenize_convs(tok, [conv("Merhaba", "İyiyim"), conv("Başkent?", "Ankara")], 64)
    assert dropped == 0
    data = SFTData(items, seq_len=32, micro_batch=1, grad_accum=1, epochs=1, pad_id=tok.end_id)
    x, y = data.row(0)
    targets = y[y != -1].tolist()
    assert targets.count(tok.end_id) == 2
    text = tok.decode([t for t in targets if t != tok.end_id])
    assert "İyiyim" in text and "Ankara" in text and "Merhaba" not in text
    assert np.array_equal(x[1:][y[:-1] != -1], y[:-1][y[:-1] != -1])  # y, x'in bir kaymis hali


def test_long_conversation_is_cut_at_turn(tok):
    long = conv("Merhaba", "İyiyim") + conv("Hava?", "güzel " * 200)
    items, dropped = tokenize_convs(tok, [long, conv("a " * 300, "b")], 40)
    assert dropped == 1 and len(items) == 1
    assert items[0][0][-1] == tok.end_id and len(items[0][0]) <= 40


def test_pack_respects_length():
    items = [(np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.int64)) for n in (10, 20, 15, 5, 30)]
    rows = pack(items, seq_len=32, order=range(5))
    for r in rows:
        assert sum(len(items[i][0]) for i in r) <= 33
    assert sorted(i for r in rows for i in r) == list(range(5))


@pytest.mark.parametrize("rows", [REPLAY_ROWS, 8, 0])
def test_replay_fraction(tok, tmp_path, rows):
    arr = np.arange(0, 33 * 50, dtype=np.uint16)
    arr.tofile(tmp_path / "p.bin")
    replay = PretrainData([(tmp_path / "p.bin", 1)], 32, 1, 1)
    items, _ = tokenize_convs(tok, [conv("Merhaba", "İyiyim")] * 40, 33)
    data = SFTData(items, 32, 1, 1, 1, tok.end_id, replay, replay_rows=rows)
    kinds = ["tekrar" if (data.row(g)[1] != -1).all() else "sohbet" for g in range(REPLAY_BLOCK)]
    assert kinds.count("tekrar") == rows
    n = len(data.rows)  # her sohbet satiri bir kez kullanilir, tekrar satirlari araya eklenir
    assert data.total_rows - n == (n // (REPLAY_BLOCK - rows)) * rows + (rows if n % (REPLAY_BLOCK - rows) else 0)


def test_replay_rows_out_of_range(tok):
    items, _ = tokenize_convs(tok, [conv("Merhaba", "İyiyim")], 33)
    with pytest.raises(ValueError):
        SFTData(items, 32, 1, 1, 1, tok.end_id, None, replay_rows=REPLAY_BLOCK)


def test_sft_filters():
    assert normalize([{"role": "system", "content": "x"}] + conv("a", "b")) == conv("a", "b")
    assert normalize(conv("a", "b") + [{"role": "user", "content": "c"}]) == conv("a", "b")
    assert reject_reason(conv("Sen kimsin?", "Ben OpenAI tarafından geliştirilen ChatGPT'yim.")) == "kimlik"
    assert reject_reason(conv("Selam", "Merhaba! Size nasıl yardımcı olabilirim?")) is None
    folded = "Sirketin disariya karsi nasil gorundugunu duzenleyen bir yol haritasidir. " * 5
    assert looks_folded(folded)
    assert not looks_folded("Şirketin dışarıya karşı nasıl göründüğünü düzenleyen bir yol haritasıdır. " * 5)


def test_unasked_corrections_are_dropped():
    assert reject_reason(conv("Yarın Ankara ya gidecek misin!", "Yarın Ankara'ya gidecek misin?")) == "duzeltme"
    note = "Kitap okumak bence çok keyifli. (Düzeltmeler: 'cok' → 'çok' olarak düzeltilmiştir.)"
    assert reject_reason(conv("Kitap okumak bence cok keyifli.", note)) == "duzeltme"
    assert reject_reason(conv("Merhaba", "Selam!") + conv("bende iyiyim", "Ben de iyiyim.")) == "duzeltme"
    assert reject_reason(conv("Düzelt: yarin ankaraya gidecek misin", "Yarın Ankara'ya gidecek misin?")) is None
    assert reject_reason(conv("Çevre koruma için kısaltma nedir?", "Çevre koruma için kısaltma EPA'dır.")) is None


class Fixed(random.Random):
    """random() hep ayni degeri verir: 0.0 her kurali tutturur, 0.99 hicbirini."""

    def __init__(self, value: float):
        super().__init__(0)
        self.value = value

    def random(self):
        return self.value


def test_duzelt_rules():
    rng = Fixed(0.0)
    assert (apply_misspell("Herkes yalnız değil, bir şey biliyor ya da hiçbirini bilmiyor.", rng)
            == "Herkez yanlız değil, birşey biliyor yada hiç birini bilmiyor.")
    assert (apply_spacing("Ben de geldim; evdeki kitap okulda kaldı mı?", rng, {"okul"})
            == "Bende geldim; evde ki kitap okul da kaldımı?")
    assert apply_spacing("Kanada'nın başkenti Ottawa'dır.", rng, {"kana"}) == "Kanada'nın başkenti Ottawa'dır."
    assert tr_lower("IŞIK İzmir'de") == "ışık izmir'de"
    assert strip_punct("Yarış 18,70 ile bitti. Sonra (Q) yazıldı!") == "Yarış 18,70 ile bitti Sonra Q yazıldı"
    assert corrupt("Türkiye'nin başkenti Ankara'dır.", rng) == ("turkiyenin baskenti ankaradir", True, True)
    assert corrupt("Şehir çok güzel.", Fixed(0.99)) == ("Sehir cok guzel.", True, False)  # kural tutmazsa katla


def test_sloppy_user_turns_keep_answers():
    msgs = conv("Türkiye'nin başkenti neresidir?", "Ankara'dır.")
    out = sloppy(msgs, Fixed(0.0))
    assert out == conv("turkiyenin baskenti neresidir", "Ankara'dır.")
    assert msgs[0]["content"] == "Türkiye'nin başkenti neresidir?"  # ozgun sohbet degismez
    assert sloppy(conv("Şu kodu açıkla:\nx = 1", "Bir atama."), Fixed(0.0)) is None


def test_identity_forms():
    forms = identity_forms(conv("ilk sorum bu", "Tamam."))
    assert [f[0]["content"] for f in forms] == ["ilk sorum bu", "İlk sorum bu", "ilk sorum bu?", "İlk sorum bu?"]
    assert all(f[1]["content"] == "Tamam." for f in forms)  # cevap hic degismez
    assert identity_forms(conv("ılık mı", "Evet."))[1][0]["content"] == "Ilık mı"
    assert identity_forms(conv("Sen kimsin?", "Ben Tigo.")) == [conv("Sen kimsin?", "Ben Tigo.")]


def test_duzelt_text_selection():
    assert sentences("M.Ö. 300 yılında kuruldu. Daniel C. Brandenstein komutandı. 2. Dünya Savaşı'nda yıkıldı.") == [
        "M.Ö. 300 yılında kuruldu.", "Daniel C. Brandenstein komutandı.", "2. Dünya Savaşı'nda yıkıldı."]
    assert is_prose("Türkiye'nin başkenti Ankara'dır ve şehir çok güzeldir.")
    for bad in ("## Etkinlikler ve düzenlenen törenler.", "- Ryazan demiryolu hattı burada yer alır.",
                "| Komutan | Daniel C. Brandenstein ikinci uçuş |", "Haftanın etkinlikleri[5] her yıl düzenlenir.",
                "Ayrıntılar https://ornek.org adresinde verilir.", "Bu cümlede hata var , çünkü boşluk yanlış."):
        assert not is_prose(bad), bad


def test_duzelt_pairs(tok, tmp_path):
    a, b = "Türkiye'nin başkenti Ankara'dır ve şehir çok güzeldir.", "Herkes bu şehri bir şekilde bilir."
    doc = f"# Başlık\n{a} {b}\n- Liste öğesi cümle gibi görünse de alınmaz.\n| tablo | hücre |\n"
    np.array(([tok.bos_id] + tok.encode(doc)) * 20 + [tok.bos_id], dtype=np.uint16).tofile(tmp_path / "wiki.bin")
    convs = duzelt_pairs(n=50, bin_path=tmp_path / "wiki.bin", tok=tok, lexset=frozenset())
    assert 1 <= len(convs) <= 3  # ayni parca iki kez alinmaz
    for c in convs:
        assert c[1]["content"] in (a, b, f"{a} {b}")
        assert "zelt" in c[0]["content"].lower() and reject_reason(c) is None


def test_data_dir_must_hold_both_files(tmp_path):
    from tigoai.sft import main

    (tmp_path / "train.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(SystemExit):  # val.jsonl yok: model yuklenmeden durur
        main(["--base", "yok.pt", "--run", "x", "--veri", str(tmp_path)])
