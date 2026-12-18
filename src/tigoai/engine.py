"""Sohbet motoru: model yukler, sohbeti sablona cevirir, cevabi parca parca akitir."""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Iterator

import torch

from . import paths
from .model import GPT, generate, load_model_file
from .tokenizer import TigoTokenizer


class ChatEngine:
    def __init__(self, model_dir: Path | None = None, tokenizer_path: Path | None = None, device: str | None = None):
        self.model_dir = model_dir or paths.MODEL_DIR
        self.tokenizer_path = tokenizer_path or paths.TOKENIZER_PATH
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self._tok: TigoTokenizer | None = None
        self.model: GPT | None = None
        self.model_name: str | None = None
        self.lock = threading.Lock()

    @property
    def tok(self) -> TigoTokenizer:
        if self._tok is None:
            self._tok = TigoTokenizer(self.tokenizer_path)
        return self._tok

    def list_models(self) -> list[dict]:
        """models/*.json: sohbet modelleri once, sonra ham (on egitim) modeller; her grupta en buyuk once,
        ayni boyda en yeni once. Ilk model varsayilandir: sonradan egitilen kucuk model one gecmesin."""
        out = []
        for p in sorted(self.model_dir.glob("*.json")):
            if not p.with_suffix(".pt").exists():
                continue
            info = json.loads(p.read_text(encoding="utf-8"))
            meta = info.get("meta", {})
            out.append({
                "ad": p.stem,
                "sohbet": meta.get("kind") == "sft",
                "parametre_M": round(meta.get("params", 0) / 1e6, 1),
                "token_B": round(meta.get("tokens", 0) / 1e9, 2),
                "tarih": meta.get("tarih", ""),
            })
        out.sort(key=lambda m: m["tarih"], reverse=True)
        return sorted(out, key=lambda m: (not m["sohbet"], -m["parametre_M"]))  # ayni boyda tarih sirasi kalir

    def load(self, name: str) -> GPT:
        if name != self.model_name:
            names = {m["ad"] for m in self.list_models()}
            if name not in names:
                raise ValueError(f"Model bulunamadi: {name}")
            self.model = None
            if self.device == "cuda":
                torch.cuda.empty_cache()
            self.model = load_model_file(self.model_dir / f"{name}.pt", device=self.device, dtype=self.dtype)
            self.model_name = name
        return self.model

    def _prompt_ids(self, messages: list[dict], max_new_tokens: int, chat: bool) -> list[int]:
        tok, limit = self.tok, self.model.cfg.seq_len - max_new_tokens
        if not chat:  # ham model: son kullanici metnini devam ettirir
            ids = [tok.bos_id] + tok.encode(messages[-1]["content"])
            return [tok.bos_id] + ids[-(limit - 1):] if len(ids) > limit else ids
        msgs = list(messages)
        ids = tok.render_chat(msgs)
        while len(ids) > limit and len(msgs) > 1:
            msgs = msgs[1:]
            if msgs and msgs[0]["role"] == "assistant":
                msgs = msgs[1:]
            ids = tok.render_chat(msgs) if msgs else []
        if len(ids) > limit:  # tek mesaj bile sigmiyor: basindan kirp
            content = tok.encode(msgs[-1]["content"])[-(limit - 4):]
            ids = [tok.bos_id, tok.user_id] + content + [tok.end_id, tok.assistant_id]
        return ids

    def stream(
        self,
        messages: list[dict],
        model_name: str,
        temperature: float = 0.7,
        top_p: float = 0.9,
        rep_penalty: float = 1.1,
        max_new_tokens: int = 300,
        stop_event: threading.Event | None = None,
        seed: int | None = None,
    ) -> Iterator[str]:
        with self.lock:
            model = self.load(model_name)
            chat = model.meta.get("kind") == "sft"
            max_new_tokens = max(1, min(max_new_tokens, model.cfg.seq_len // 2))
            ids = self._prompt_ids(messages, max_new_tokens, chat)
            tok = self.tok
            stops = {tok.end_id, tok.bos_id, tok.user_id} if chat else {tok.bos_id}
            gen = torch.Generator(device=self.device)
            gen.manual_seed(seed if seed is not None else torch.seed() % 2**31)
            pending: list[int] = []
            emitted = ""
            for t in generate(model, ids, max_new_tokens, stop_ids=stops, temperature=temperature, top_k=0,
                              top_p=top_p, rep_penalty=rep_penalty, generator=gen):
                if stop_event is not None and stop_event.is_set():
                    return
                pending.append(t)
                text = tok.decode(pending)
                if text.endswith("�"):  # yarim UTF-8 karakter: sonraki tokeni bekle
                    continue
                if len(text) > len(emitted):
                    yield text[len(emitted):]
                    emitted = text

    def answer(self, prompt: str, model_name: str, **kw) -> str:
        return "".join(self.stream([{"role": "user", "content": prompt}], model_name, **kw))
