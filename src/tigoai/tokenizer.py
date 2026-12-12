"""TigoAI tokenizer: kendi verimizde egitilen byte-level BPE.

Ozel tokenlar ilk sirada eklenir, bu yuzden id'leri sabittir:
<|bos|>=0, <|kullanici|>=1, <|asistan|>=2, <|son|>=3.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

BOS, USER, ASSISTANT, END = "<|bos|>", "<|kullanici|>", "<|asistan|>", "<|son|>"
SPECIAL_TOKENS = [BOS, USER, ASSISTANT, END]

# Turkce icin on bolme: kelime (onundeki bosluk/kesme isaretiyle, or. " ev", "'de"),
# tek tek rakamlar, noktalama dizileri, satir sonlari ve bosluklar.
SPLIT_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?\p{L}+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


def _untrained() -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(SPLIT_PATTERN), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    return tok


def train_tokenizer(
    texts: Iterable[str],
    vocab_size: int = 32768,
    out_path: Path | None = None,
    show_progress: bool = True,
) -> "TigoTokenizer":
    """Metin akisindan BPE egitir; out_path verilirse kaydeder."""
    tok = _untrained()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=show_progress,
    )
    tok.train_from_iterator(texts, trainer=trainer)
    if out_path is not None:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        tok.save(str(out_path))
    return TigoTokenizer(tok)


class TigoTokenizer:
    def __init__(self, tok: Tokenizer | str | Path):
        if not isinstance(tok, Tokenizer):
            tok = Tokenizer.from_file(str(tok))
        # Metnin icindeki "<|son|>" gibi yazilar ozel token sayilmaz (enjeksiyona karsi).
        tok.encode_special_tokens = True
        self.tk = tok
        self.bos_id = tok.token_to_id(BOS)
        self.user_id = tok.token_to_id(USER)
        self.assistant_id = tok.token_to_id(ASSISTANT)
        self.end_id = tok.token_to_id(END)
        self.vocab_size = tok.get_vocab_size()
        self.special_ids = {self.bos_id, self.user_id, self.assistant_id, self.end_id}

    def encode(self, text: str) -> list[int]:
        return self.tk.encode(text, add_special_tokens=False).ids

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        return [e.ids for e in self.tk.encode_batch(texts, add_special_tokens=False)]

    def decode(self, ids: Iterable[int]) -> str:
        return self.tk.decode(list(ids), skip_special_tokens=True)

    def _role_id(self, role: str) -> int:
        if role == "user":
            return self.user_id
        if role == "assistant":
            return self.assistant_id
        raise ValueError(f"Bilinmeyen rol: {role}")

    def render_chat(self, messages: list[dict], add_generation_prompt: bool = True) -> list[int]:
        """Sohbeti model girdisine cevirir; sonuna <|asistan|> ekleyerek cevaba hazirlar."""
        ids = [self.bos_id]
        for m in messages:
            ids.append(self._role_id(m["role"]))
            ids.extend(self.encode(m["content"]))
            ids.append(self.end_id)
        if add_generation_prompt:
            ids.append(self.assistant_id)
        return ids

    def render_for_training(self, messages: list[dict]) -> tuple[list[int], list[int]]:
        """(ids, mask): mask=1 olan tokenlar tahmin edilir (asistan metni + kapanis <|son|>)."""
        ids, mask = [self.bos_id], [0]
        for m in messages:
            is_assistant = m["role"] == "assistant"
            ids.append(self._role_id(m["role"]))
            mask.append(0)
            content = self.encode(m["content"])
            ids.extend(content)
            mask.extend([1 if is_assistant else 0] * len(content))
            ids.append(self.end_id)
            mask.append(1 if is_assistant else 0)
        return ids, mask
