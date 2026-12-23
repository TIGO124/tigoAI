from types import SimpleNamespace

import pytest
import torch

from tigoai import paths
from tigoai.model import GPT, ModelConfig, save_model_file
from tigoai.restore import ChatFixer, Restorer
from tigoai.tokenizer import train_tokenizer
from tigoai.uzman import CHUNK, DEFAULT, FixChain, build_fixer, lev, merge_fix

LEX = frozenset({"geldi", "kızım", "kaldım", "güzel", "ankara", "çok", "iyi", "herkes", "okul", "da", "okulda"})


def test_lev():
    assert lev("herkez", "herkes") == 1 and lev("yanliz", "yalniz") == 2 and lev("", "abc") == 3


@pytest.mark.parametrize("restored, fixed, want", [
    ("ankara güzel", "Ankara güzel.", "Ankara güzel."),  # buyuk harf ve noktalama alinir
    ("okul da kaldım", "okulda kaldım", "okulda kaldım"),  # yalniz bosluk degismis
    ("herkez geldi", "Herkes geldi.", "Herkes geldi."),  # sozlukte olmayan kelimede 1 harf
    ("kızım geldi", "hanım geldi", "kızım geldi"),  # gecerli kelime yeniden yazilmaz
    ("Hükümetinin", "Hükûmetinin", "Hükümetinin"),  # aksan karari onaricida
    ("Uğur seçimi", "Ümit Ögür seçimi bana ait.", "Uğur seçimi"),  # ekleme ve yeniden yazma reddedilir
    ("çok iyi", "", "çok iyi"),  # bos uzman cevabi metni silmez
])
def test_merge_fix_takes_only_safe_changes(restored, fixed, want):
    assert merge_fix(restored, fixed, LEX) == want


def test_fix_chain_runs_line_by_line():
    calls = []

    def fix(text):
        calls.append(text)
        return {"çok iyi": "Çok iyi.", "herkez geldi": "Herkes\ngeldi."}[text]

    restorer = SimpleNamespace(restore=lambda s: s.replace("cok", "çok"))
    chain = FixChain(restorer, SimpleNamespace(restore=fix), lexset=LEX)
    assert chain.restore("  cok iyi\n\nherkez geldi \n") == "  Çok iyi.\n\nHerkes geldi. \n"
    assert calls == ["çok iyi", "herkez geldi"]  # bos satir uzmana gitmez


@pytest.fixture
def model_dir(tmp_path, monkeypatch):
    tok = train_tokenizer(["Bugün hava çok güzel. Herkes geldi."] * 40, vocab_size=300,
                          out_path=tmp_path / "tokenizer.json", show_progress=False)
    lex = tmp_path / "sozluk.tsv"
    lex.write_text("çok\t500\ngüzel\t300\ncok\t50\n", encoding="utf-8")
    monkeypatch.setattr(paths, "LEXICON_PATH", lex)
    torch.manual_seed(0)
    model = GPT(ModelConfig(vocab_size=tok.vocab_size, seq_len=128, n_layer=1, n_head=2, d_model=32, d_ff=64))
    save_model_file(model, tmp_path / "models" / "ham.pt", {"kind": "pretrain", "params": model.n_params(), "tokens": 0})
    return SimpleNamespace(path=tmp_path / "models", tok=tmp_path / "tokenizer.json", model=model)


def test_build_fixer_uses_specialist_only_when_present(model_dir):
    kw = dict(tokenizer=model_dir.tok, model_dir=model_dir.path, device="cpu")
    assert isinstance(build_fixer(**kw), Restorer)  # uzman dosyasi yok: yalniz onarici
    save_model_file(model_dir.model, model_dir.path / f"{DEFAULT}.pt", {"kind": "sft", "params": 1, "tokens": 0})
    chain = build_fixer(**kw)
    assert isinstance(chain, FixChain) and isinstance(chain.fixer, ChatFixer) and chain.fixer.max_chars == CHUNK
    assert chain.lexset == {"çok", "güzel"}  # sozlukte en az 100 kez gecen bicimler
    assert isinstance(chain.restore("cok guzel"), str)
    assert isinstance(build_fixer(uzman="yok", **kw), Restorer)
    with pytest.raises(FileNotFoundError):
        build_fixer(uzman="duzeltici/olmayan", **kw)
