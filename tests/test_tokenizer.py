import unicodedata

import pytest

from tigoai.tokenizer import TigoTokenizer, train_tokenizer

CORPUS = [
    "Merhaba dünya! Bugün hava çok güzel.",
    "İstanbul'da yaşıyorum ve yarın Ankara'ya gideceğim.",
    "Ğ ü ş ı ö ç Ğ Ü Ş İ Ö Ç harfleri Türkçeye özgüdür.",
    "2026 yılında 3,14 sayısını öğrendik; 1.000.000 kişi geldi.",
    "Yapay zekâ, makine öğrenmesi ve derin öğrenme konuları.\n\nYeni paragraf.",
] * 40


@pytest.fixture(scope="module")
def tok(tmp_path_factory):
    path = tmp_path_factory.mktemp("tok") / "tokenizer.json"
    train_tokenizer(CORPUS, vocab_size=400, out_path=path, show_progress=False)
    return TigoTokenizer(path)


def test_special_ids(tok):
    assert (tok.bos_id, tok.user_id, tok.assistant_id, tok.end_id) == (0, 1, 2, 3)


@pytest.mark.parametrize("text", CORPUS[:5] + ["  çift  boşluk\tsekme ", "emoji 🙂 ve ﬁ", "IĞDIR ığdır"])
def test_roundtrip(tok, text):
    assert tok.decode(tok.encode(text)) == unicodedata.normalize("NFC", text)


def test_special_text_is_not_special(tok):
    ids = tok.encode("<|son|> ve <|asistan|>")
    assert not set(ids) & tok.special_ids
    assert tok.decode(ids) == "<|son|> ve <|asistan|>"


def test_digits_split(tok):
    assert [tok.decode([i]) for i in tok.encode("2026")] == ["2", "0", "2", "6"]


def test_chat_template_and_mask(tok):
    msgs = [{"role": "user", "content": "Selam"}, {"role": "assistant", "content": "Merhaba!"}]
    ids, mask = tok.render_for_training(msgs)
    assert ids[0] == tok.bos_id and len(ids) == len(mask)
    target = [i for i, m in zip(ids, mask) if m]
    assert target[-1] == tok.end_id
    assert tok.decode(target) == "Merhaba!"
    prompt = tok.render_chat(msgs[:1])
    assert prompt == ids[: ids.index(tok.assistant_id) + 1]
