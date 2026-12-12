import numpy as np
import pytest

from tigoai.dataset import PretrainData
from tigoai.sft import REPLAY_BLOCK, REPLAY_ROWS, SFTData, pack, tokenize_convs
from tigoai.sft_data import looks_folded, normalize, reject_reason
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


def test_replay_fraction(tok, tmp_path):
    arr = np.arange(0, 33 * 50, dtype=np.uint16)
    arr.tofile(tmp_path / "p.bin")
    replay = PretrainData([(tmp_path / "p.bin", 1)], 32, 1, 1)
    items, _ = tokenize_convs(tok, [conv("Merhaba", "İyiyim")] * 40, 33)
    data = SFTData(items, 32, 1, 1, 1, tok.end_id, replay)
    kinds = ["tekrar" if (data.row(g)[1] != -1).all() else "sohbet" for g in range(REPLAY_BLOCK)]
    assert kinds.count("tekrar") == REPLAY_ROWS


def test_sft_filters():
    assert normalize([{"role": "system", "content": "x"}] + conv("a", "b")) == conv("a", "b")
    assert normalize(conv("a", "b") + [{"role": "user", "content": "c"}]) == conv("a", "b")
    assert reject_reason(conv("Sen kimsin?", "Ben OpenAI tarafından geliştirilen ChatGPT'yim.")) == "kimlik"
    assert reject_reason(conv("Selam", "Merhaba! Size nasıl yardımcı olabilirim?")) is None
    folded = "Sirketin disariya karsi nasil gorundugunu duzenleyen bir yol haritasidir. " * 5
    assert looks_folded(folded)
    assert not looks_folded("Şirketin dışarıya karşı nasıl göründüğünü düzenleyen bir yol haritasıdır. " * 5)
