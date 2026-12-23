"""Yerel sohbet sunucusu (sadece 127.0.0.1): FastAPI + SSE.

Ornek: python -m tigoai.server --ac
"""
from __future__ import annotations

import argparse
import asyncio
import json
import socket
import threading
import time
import webbrowser
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from . import paths
from .engine import ChatEngine
from .uzman import build_fixer

WEB = Path(__file__).parent / "web"


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=20_000)


class ChatIn(BaseModel):
    model: str = Field(min_length=1, max_length=100)
    messages: list[Message] = Field(min_length=1, max_length=200)
    sicaklik: float = Field(0.7, ge=0.0, le=2.0)
    top_p: float = Field(0.9, ge=0.05, le=1.0)
    tekrar_cezasi: float = Field(1.1, ge=1.0, le=2.0)
    max_token: int = Field(300, ge=8, le=1000)


class FixIn(BaseModel):
    metin: str = Field(min_length=1, max_length=3000)


def create_app(engine: ChatEngine | None = None, restorer=None, restorer_model: str | None = None,
               uzman: str | None = None) -> FastAPI:
    """restorer: restore(metin) -> metin olan nesne; bos ise ilk /api/duzelt isteginde yuklenir.
    restorer_model: onaricinin models/ adi (bos: en buyuk ham model). uzman: bkz. uzman.build_fixer."""
    app = FastAPI(title="TigoAI")
    app.state.engine = engine or ChatEngine()
    app.state.restorer = restorer
    load_lock = threading.Lock()

    def get_restorer():
        with load_lock:  # ayni anda gelen iki istek modeli iki kez yuklemesin
            if app.state.restorer is None:
                eng: ChatEngine = app.state.engine
                app.state.restorer = build_fixer(restorer_model, uzman, tokenizer=eng.tokenizer_path,
                                                 model_dir=eng.model_dir, device=eng.device)
            return app.state.restorer

    @app.get("/")
    def index():
        return FileResponse(WEB / "index.html")

    @app.get("/api/modeller")
    def modeller():
        eng: ChatEngine = app.state.engine
        models = eng.list_models()
        ready = app.state.restorer is not None or (paths.LEXICON_PATH.exists() and bool(models))
        return {"modeller": models, "cihaz": eng.device, "duzelt": ready}

    @app.post("/api/duzelt")
    def duzelt(req: FixIn):
        t0 = time.time()
        try:
            fixer = get_restorer()
        except FileNotFoundError as e:
            raise HTTPException(503, str(e)) from None
        return {"sonuc": fixer.restore(req.metin), "sure": round(time.time() - t0, 2)}

    @app.post("/api/sohbet")
    async def sohbet(req: ChatIn):
        eng: ChatEngine = app.state.engine
        if req.messages[-1].role != "user":
            raise HTTPException(400, "Son mesaj kullanicidan olmali")
        if req.model not in {m["ad"] for m in eng.list_models()}:
            raise HTTPException(404, f"Model yok: {req.model}")
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        stop = threading.Event()
        msgs = [m.model_dump() for m in req.messages]

        def worker():
            t0, n = time.time(), 0
            try:
                for piece in eng.stream(msgs, req.model, req.sicaklik, req.top_p, req.tekrar_cezasi,
                                        req.max_token, stop_event=stop):
                    n += 1
                    loop.call_soon_threadsafe(q.put_nowait, {"t": piece})
                loop.call_soon_threadsafe(q.put_nowait, {"bitti": True, "parca": n,
                                                         "sure": round(time.time() - t0, 2)})
            except Exception as e:  # istemciye hata olarak ilet
                loop.call_soon_threadsafe(q.put_nowait, {"hata": str(e)[:300]})

        threading.Thread(target=worker, daemon=True).start()

        async def events():
            try:
                while True:
                    item = await q.get()
                    yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"
                    if "t" not in item:
                        break
            finally:
                stop.set()  # istemci koptu veya bitti: uretimi durdur

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    return app


def free_port(start: int, tries: int = 20) -> int:
    for port in range(start, start + tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise SystemExit("Bos port bulunamadi")


def main(argv: list[str] | None = None) -> None:
    import uvicorn

    ap = argparse.ArgumentParser(description="TigoAI sohbet sunucusu")
    ap.add_argument("--port", type=int, default=7510)
    ap.add_argument("--ac", action="store_true", help="tarayiciyi ac")
    ap.add_argument("--duzeltici", help="onarici model adi (bos: en buyuk ham model; 4 GB VDS'de 'mini2' az RAM ister)")
    ap.add_argument("--uzman", help="uzman duzeltici: models/ altindaki ad ya da .pt yolu (bos: "
                                    "models/duzeltici/duzeltici-mini2-lr03.pt varsa o; 'yok': yalniz onarici)")
    args = ap.parse_args(argv)
    port = free_port(args.port)
    url = f"http://127.0.0.1:{port}"
    print(f"TigoAI sohbet: {url}  (kapatmak icin bu pencerede Ctrl+C)", flush=True)
    if args.ac:
        threading.Timer(1.5, webbrowser.open, args=(url,)).start()
    uvicorn.run(create_app(restorer_model=args.duzeltici, uzman=args.uzman), host="127.0.0.1", port=port,
                log_level="warning")


if __name__ == "__main__":
    main()
