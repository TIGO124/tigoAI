import json

import pytest
import torch
from fastapi.testclient import TestClient

from tigoai.engine import ChatEngine
from tigoai.model import GPT, ModelConfig, save_model_file
from tigoai.server import create_app
from tigoai.tokenizer import train_tokenizer


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    root = tmp_path_factory.mktemp("srv")
    tok_path = root / "tokenizer.json"
    tok = train_tokenizer(["Merhaba dünya, nasılsın? İyiyim teşekkürler."] * 30, vocab_size=300,
                          out_path=tok_path, show_progress=False)
    torch.manual_seed(0)
    model = GPT(ModelConfig(vocab_size=tok.vocab_size, seq_len=128, n_layer=1, n_head=2, d_model=32, d_ff=64))
    save_model_file(model, root / "models" / "deneme-sohbet.pt", {"kind": "sft", "params": model.n_params(), "tokens": 0})
    save_model_file(model, root / "models" / "deneme-ham.pt", {"kind": "pretrain", "params": model.n_params(), "tokens": 0})
    return ChatEngine(model_dir=root / "models", tokenizer_path=tok_path, device="cpu")


@pytest.fixture(scope="module")
def client(engine):
    return TestClient(create_app(engine))


def test_terminal_chat(engine, capsys, monkeypatch):
    from tigoai import chat_cli

    asked, real = [], engine.stream
    monkeypatch.setattr(engine, "stream", lambda msgs, name, **kw: (asked.append(name), real(msgs, name, **kw))[1])
    inputs = iter(["Merhaba", "/model", "/model 2", "Selam", "/sıcaklık 0,9", "/bilmem", "/yeni", "/ÇIK"])
    chat_cli.main(["--max-token", "8"], engine=engine, read=lambda prompt: next(inputs))
    out = capsys.readouterr().out
    assert "\x1b[" not in out  # terminal degilken renk kodu yok
    assert out.startswith("TigoAI  deneme-sohbet") and asked == ["deneme-sohbet", "deneme-ham"]
    assert "1  deneme-sohbet" in out and "seçili" in out and "Model: deneme-ham. Yeni sohbet başladı." in out
    assert "Sıcaklık: 0,9" in out and "Bilinmeyen komut" in out and "Yeni sohbet." in out


class FakeFixer:
    def restore(self, text):
        return text.replace("cok", "çok")


def test_terminal_fix(engine, capsys):
    from tigoai import chat_cli

    inputs = iter(["/düzelt cok  iyi", "/duzelt", "/cik"])
    chat_cli.main([], engine=engine, read=lambda prompt: next(inputs), restorer=FakeFixer())
    out = capsys.readouterr().out
    assert "çok  iyi" in out and "Örnek: /duzelt" in out


def test_fix_endpoint(engine):
    c = TestClient(create_app(engine, restorer=FakeFixer()))
    assert c.get("/api/modeller").json()["duzelt"] is True
    r = c.post("/api/duzelt", json={"metin": "cok iyi"})
    assert r.status_code == 200 and r.json()["sonuc"] == "çok iyi" and r.json()["sure"] >= 0
    assert c.post("/api/duzelt", json={"metin": ""}).status_code == 422
    assert c.post("/api/duzelt", json={"metin": "a" * 3001}).status_code == 422


def test_fix_loads_chain_once(engine, monkeypatch):
    from tigoai import chat_cli, server

    seen = []
    fake = lambda *a, **kw: (seen.append((a, kw)), FakeFixer())[1]
    monkeypatch.setattr(server, "build_fixer", fake)
    c = TestClient(create_app(engine, restorer_model="mini2", uzman="yok"))
    assert c.post("/api/duzelt", json={"metin": "cok iyi"}).json()["sonuc"] == "çok iyi"
    assert c.post("/api/duzelt", json={"metin": "cok"}).status_code == 200
    assert len(seen) == 1 and seen[0][0] == ("mini2", "yok")
    monkeypatch.setattr(chat_cli, "build_fixer", fake)
    inputs = iter(["/duzelt cok iyi", "/duzelt cok", "/cik"])
    chat_cli.main(["--uzman", "yok"], engine=engine, read=lambda prompt: next(inputs))
    assert len(seen) == 2 and seen[1][1]["uzman"] == "yok"


def test_fix_without_lexicon(engine, monkeypatch, tmp_path):
    from tigoai import paths

    monkeypatch.setattr(paths, "LEXICON_PATH", tmp_path / "yok.tsv")
    c = TestClient(create_app(engine))
    assert c.get("/api/modeller").json()["duzelt"] is False
    r = c.post("/api/duzelt", json={"metin": "cok iyi"})
    assert r.status_code == 503 and "restore sozluk" in r.json()["detail"]


def test_terminal_chat_without_models(tmp_path, capsys):
    from tigoai import chat_cli

    chat_cli.main([], engine=ChatEngine(model_dir=tmp_path, device="cpu"), read=lambda prompt: "/cik")
    assert "Henüz eğitilmiş model yok" in capsys.readouterr().out


MENU_MODELS = [{"ad": "a-sohbet", "sohbet": True, "parametre_M": 26.7}, {"ad": "b", "sohbet": False, "parametre_M": 26.7}]


@pytest.fixture
def menu_session():
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        yield inp


@pytest.mark.parametrize("keys, line", [
    ("merhaba\r", "merhaba"),
    ("1/2\r", "1/2"),  # '/' satir ortasinda menu acmaz
    ("/yen\r", "/yeni"),  # arama + Enter calistirir
    ("/\x1b[B\x1b[B\x1b[B\r", "/yardim"),  # oklarla secim
    ("/sıc 0.8\r", "/sicaklik 0.8"),  # bosluk komutu satira yazar, deger elle yazilir
    ("/mo\r\x1b[B\r", "/model b"),  # /model model listesini acar
    ("/zzz\r\x7f\x7f\x7f\x7fselam\r", "selam"),  # sonuc yok; bos aramada geri silme menuyu kapatir
])
def test_menu_prompt_keys(menu_session, keys, line):
    from tigoai.chat_cli import MenuPrompt

    menu_session.send_text(keys)
    assert MenuPrompt(lambda: MENU_MODELS, lambda: "a-sohbet").run() == line


def test_menu_prompt_mouse(menu_session):
    from prompt_toolkit.data_structures import Point
    from prompt_toolkit.mouse_events import MouseButton, MouseEvent, MouseEventType

    from tigoai.chat_cli import MenuPrompt

    menu, done = MenuPrompt(lambda: MENU_MODELS, lambda: "a-sohbet"), []
    menu.app.exit = lambda result=None, **kw: done.append(result)
    event = lambda kind: MouseEvent(Point(0, 0), kind, MouseButton.LEFT, frozenset())
    menu.open("komut")
    assert sum(len(f) == 3 for f in menu._menu()) == 3 * len(menu.matches())  # her satir tiklanabilir
    menu._click(0)(event(MouseEventType.SCROLL_DOWN))
    assert menu.index == 1
    menu._click(1)(event(MouseEventType.MOUSE_UP))  # /model
    assert menu.mode == "model" and "seçili" in menu.matches()[0][1]
    menu._click(1)(event(MouseEventType.MOUSE_UP))
    assert done == ["/model b"] and menu.buf.text == "/model b"


def events(resp):
    return [json.loads(line[6:]) for line in resp.iter_lines() if line.startswith("data: ")]


def test_lists_models(client):
    data = client.get("/api/modeller").json()
    names = [m["ad"] for m in data["modeller"]]
    assert names[0] == "deneme-sohbet" and "deneme-ham" in names  # sohbet modelleri once


def test_default_model_is_biggest_chat_model(tmp_path):
    for name, kind, params, tarih in [("buyuk-eski", "sft", 110e6, "2026-12-17T13:19"),
                                      ("kucuk-yeni", "sft", 26.7e6, "2026-12-18T06:01"),
                                      ("buyuk-yeni", "sft", 110e6, "2026-12-18T00:45"),
                                      ("ham", "pretrain", 110e6, "2026-12-17T12:30")]:
        meta = {"kind": kind, "params": params, "tokens": 0, "tarih": tarih}
        (tmp_path / f"{name}.json").write_text(json.dumps({"meta": meta}), encoding="utf-8")
        (tmp_path / f"{name}.pt").touch()
    names = [m["ad"] for m in ChatEngine(model_dir=tmp_path, device="cpu").list_models()]
    assert names == ["buyuk-yeni", "buyuk-eski", "kucuk-yeni", "ham"]  # sonra egitilen kucuk model one gecmez


@pytest.mark.parametrize("model", ["deneme-sohbet", "deneme-ham"])
def test_chat_streams(client, model):
    body = {"model": model, "messages": [{"role": "user", "content": "Merhaba"}], "max_token": 20, "sicaklik": 0.8}
    with client.stream("POST", "/api/sohbet", json=body) as resp:
        assert resp.status_code == 200
        evs = events(resp)
    assert evs[-1].get("bitti") is True
    assert all("t" in e for e in evs[:-1])


def test_rejects_bad_requests(client):
    msg = [{"role": "user", "content": "x"}]
    assert client.post("/api/sohbet", json={"model": "yok", "messages": msg}).status_code == 404
    assert client.post("/api/sohbet", json={"model": "../secret", "messages": msg}).status_code == 404
    assert client.post("/api/sohbet", json={"model": "deneme-sohbet", "messages": msg, "sicaklik": 5}).status_code == 422
    last_assistant = [{"role": "assistant", "content": "x"}]
    assert client.post("/api/sohbet", json={"model": "deneme-sohbet", "messages": last_assistant}).status_code == 400
    assert client.get("/").status_code == 200
