"""Tokenizer from the manifest's tokenizer.json, plus the bytes -> id map needed to read Ollama's logprobs.

Ollama's raw mode adds no BOS, so neither does `encode`."""
from __future__ import annotations

import json

from tokenizers import Tokenizer

from .store import OllamaStore

EOS_ID = 200006            # <|content_model_end_sampling|>
ENDOFTEXT_ID = 199999
BEGIN_OF_TEXT_ID = 200028


def bytes_to_unicode() -> dict[int, str]:
    """GPT-2 byte-level BPE alphabet: every byte value gets a printable unicode character."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    extra = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + extra)
            extra += 1
    return dict(zip(bs, map(chr, cs)))


class InklingTokenizer:
    def __init__(self, store: OllamaStore):
        path = store.config_path("tokenizer.json")
        self._tok = Tokenizer.from_file(str(path))
        data = json.loads(path.read_text())
        decoder = {char: byte for byte, char in bytes_to_unicode().items()}
        self._by_bytes: dict[bytes, int] = {}
        for token, idx in data["model"]["vocab"].items():
            raw = bytes(decoder[c] for c in token)   # KeyError here means the vocab is not byte-level BPE
            if self._by_bytes.setdefault(raw, idx) != idx:
                raise ValueError(f"two vocab entries decode to the same bytes {raw!r}")
        self._added = {t["content"]: t["id"] for t in data.get("added_tokens", [])}

    def encode(self, text: str) -> list[int]:
        return self._tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int]) -> str:
        return self._tok.decode(ids, skip_special_tokens=False)

    def id_for(self, raw: bytes, text: str) -> int:
        """Token id of one Ollama logprob entry (its `bytes` and `token` fields)."""
        if text in self._added:
            return self._added[text]
        if raw in self._by_bytes:
            return self._by_bytes[raw]
        raise KeyError(f"no token for bytes {raw!r} (text {text!r})")
