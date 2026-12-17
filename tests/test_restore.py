from types import SimpleNamespace

import pytest
import torch

from tigoai import restore as restore_mod
from tigoai.model import GPT, ModelConfig, save_model_file
from tigoai.restore import (ChatFixer, Restorer, accent_variants, aligned_hits, chunk_text, consistent, evaluate,
                            fold, load_lexicon, load_scorer, loose_words, score)
from tigoai.tokenizer import train_tokenizer

TEXT = "Bugün hava çok güzel. Sınavdan önce çok sıkıldım, kitaplarımız masada. İstanbul'da akşam yürüyüşü."


@pytest.fixture(scope="module")
def restorer(tmp_path_factory):
    root = tmp_path_factory.mktemp("onarici")
    tok = train_tokenizer([TEXT] * 40, vocab_size=320, out_path=root / "tokenizer.json", show_progress=False)
    lex_path = root / "sozluk.tsv"
    words = ["çok", "cok", "güzel", "kitaplarımız", "sıkıldım", "sikildim", "hava", "önce", "akşam"]
    lex_path.write_text("".join(f"{w}\t{10 - i}\n" for i, w in enumerate(words)), encoding="utf-8")
    torch.manual_seed(0)
    model = GPT(ModelConfig(vocab_size=tok.vocab_size, seq_len=128, n_layer=1, n_head=2, d_model=32, d_ff=64)).eval()
    return Restorer(model, lexicon=lex_path, tokenizer=tok, device="cpu", beam=2, ctx=24)


def test_fold_and_variants():
    assert fold("Şükrü İĞNE ılık") == "Sukru IGNE ilik"
    v = accent_variants("sic")
    assert v[0] == "sic" and len(v) == 8 and "şıç" in v and len(set(v)) == 8
    assert accent_variants("ab") == ["ab"]


def test_consistent_keeps_typed_turkish_letters():
    assert consistent("sıkildim", "sıkıldım")
    assert not consistent("sıkildim", "sikildim")  # yazilan 'ı' degisemez


def test_lexicon_orders_by_frequency(restorer):
    assert restorer.lex["cok"] == ["çok", "cok"]
    assert restorer.candidates("cok") == ["çok", "cok"]
    assert restorer.candidates("sıkildim") == ["sıkıldım", "sıkildim"]  # sadece yazilanla uyumlu bicim + yazilan


def test_unknown_word_uses_known_prefix(restorer):
    cands = restorer.candidates("kitaplarimizdan")
    assert cands[0] == "kitaplarımızdan" and cands[-1] == "kitaplarimizdan"
    assert all(c.startswith("kitaplarımız") for c in cands[:-1])


def test_score_matches_full_forward(restorer):
    m = restorer.model
    ctx, cands = [0, 5, 9, 12], [[7], [7, 8, 9], [3, 4], [11, 2, 6, 1]]
    got = score(m, ctx, cands, chunk=2)
    for c, g in zip(cands, got):
        with torch.no_grad():
            logp = torch.log_softmax(m(torch.tensor([ctx + c]))[0].float(), -1)
        ref = sum(float(logp[len(ctx) - 1 + i, t]) for i, t in enumerate(c))
        assert abs(g - ref) < 1e-4


def test_restore_keeps_shape_and_skips(restorer):
    text = "  cok guzel,\nsıkildim  https://ornek.com/cok  2024'te cok\t"
    out = restorer.restore(text)
    assert fold(out) == fold(text)  # sadece aksanlar degisebilir
    assert [len(p) for p in out.split(" ")] == [len(p) for p in text.split(" ")]  # bosluk ve satirlar ayni
    assert "https://ornek.com/cok" in out and "2024'te" in out
    assert "sıkıldım" in out or "sıkildim" in out  # yazilan 'ı' korunur
    assert restorer.restore("") == "" and restorer.restore(" \n") == " \n"


def test_unigram_baseline(restorer):
    assert restorer.unigram("cok guzel hava") == "çok güzel hava"


def test_load_scorer_prefers_base_model_and_reads_checkpoints(restorer, tmp_path):
    m = restorer.model
    save_model_file(m, tmp_path / "a-sohbet.pt", {"kind": "sft", "params": m.n_params(), "tokens": 0})
    save_model_file(m, tmp_path / "b-ham.pt", {"kind": "pretrain", "params": m.n_params(), "tokens": 0})
    assert load_scorer(None, "cpu", torch.float32, model_dir=tmp_path).meta["kind"] == "pretrain"
    torch.save({"model": m.state_dict(), "model_config": m.cfg.to_dict()}, tmp_path / "latest.pt")
    ck = load_scorer(str(tmp_path / "latest.pt"), "cpu", torch.float32)
    x = torch.tensor([[1, 2, 3, 4]])
    with torch.no_grad():
        assert torch.allclose(ck(x), m(x), atol=1e-5)


def test_missing_lexicon_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="restore sozluk"):
        load_lexicon(tmp_path / "yok.tsv")


def test_aligned_hits_survive_spacing_fix():
    gold = "Ben de geldim bugün.".split()
    assert aligned_hits(gold, "Bende geldim bugün.".split()) == [False, False, True, True]  # zip: hepsi yanlis
    assert aligned_hits(gold, gold) == [True] * 4
    assert loose_words("IŞIK, İzmir’de  ve -") == ["ışık", "izmir'de", "ve"]


def test_chat_fixer_prompt_is_greedy_copy(restorer, monkeypatch):
    tok, seen = restorer.tok, {}

    def fake_generate(model, ids, max_new_tokens, stop_ids=None, **kw):
        seen.update(ids=ids, stops=stop_ids, **kw)
        yield from tok.encode("çok güzel")

    monkeypatch.setattr(restore_mod, "generate", fake_generate)
    fixer = ChatFixer(restorer.model, tokenizer=tok, device="cpu")
    assert fixer.restore(" cok guzel ") == "çok güzel"
    assert seen["ids"] == tok.render_chat([{"role": "user", "content": "Düzelt: cok guzel"}])
    assert seen["temperature"] == 0 and seen["rep_penalty"] == 1.0 and tok.end_id in seen["stops"]
    assert fixer.restore(" \n") == " \n"
    assert fixer.restore("cok\n\ncok") == "çok güzel\n\nçok güzel"  # satirlar ayri duzeltilir


def test_chunk_text_groups_sentences():
    text = "Bir. İki iki. " + "uzun " * 60  # sonu noktalamasiz: kelime sinirindan bolunur
    parts = chunk_text(text, max_chars=40)
    assert parts[0] == "Bir. İki iki." and all(len(p) <= 40 for p in parts)
    assert " ".join(parts).split() == text.split()


def test_chat_fixer_runs_real_model(restorer):
    assert isinstance(ChatFixer(restorer.model, tokenizer=restorer.tok, device="cpu").restore("cok guzel"), str)


def test_evaluate_compares_methods(restorer, monkeypatch, capsys):
    import tigoai.sft_data as sft_data

    paras = ["Bugün hava çok güzel, akşam yürüyüşü.", "Sınavdan önce çok sıkıldım."]
    golds = iter(paras * 2)
    fixer = SimpleNamespace(restore=lambda s: next(golds))  # her paragrafta ozgun metni veren duzeltici
    res = evaluate(restorer, fixer=fixer, paras=paras)
    assert set(res) == {"girdi", "sozluk", "onarici", "sohbet"}
    assert res["sohbet"] == 1.0 and res["girdi"] < res["sozluk"]
    monkeypatch.setattr(sft_data, "load_lexset", lambda: frozenset({"hava"}))
    res = evaluate(restorer, fixer=fixer, paras=paras, bozma="karisik")
    assert res["sohbet"] == 1.0 and res["girdi"] < 1.0
    assert "gevşek" in capsys.readouterr().out
