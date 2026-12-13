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


def test_terminal_chat_without_models(tmp_path, capsys):
    from tigoai import chat_cli

    chat_cli.main([], engine=ChatEngine(model_dir=tmp_path, device="cpu"), read=lambda prompt: "/cik")
    assert "Henüz eğitilmiş model yok" in capsys.readouterr().out


def events(resp):
    return [json.loads(line[6:]) for line in resp.iter_lines() if line.startswith("data: ")]


def test_lists_models(client):
    data = client.get("/api/modeller").json()
    names = [m["ad"] for m in data["modeller"]]
    assert names[0] == "deneme-sohbet" and "deneme-ham" in names  # sohbet modelleri once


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
