"""Tokenizers behind one interface, plus an incremental decoder for streaming."""

from __future__ import annotations

from typing import Protocol


class Tokenizer(Protocol):
    eos_token_id: int

    def encode(self, text: str) -> list[int]: ...

    def decode(self, ids: list[int]) -> str: ...


class HFTokenizer:
    def __init__(self, name: str = "distilgpt2"):
        from transformers import AutoTokenizer

        self._tok = AutoTokenizer.from_pretrained(name)
        self.eos_token_id = int(self._tok.eos_token_id)

    def encode(self, text: str) -> list[int]:
        return self._tok.encode(text)

    def decode(self, ids: list[int]) -> str:
        return self._tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)


class ByteTokenizer:
    """UTF-8 bytes as tokens (0-255), 256 = EOS. Used with the tiny random test model."""

    eos_token_id = 256

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: list[int]) -> str:
        return bytes(i for i in ids if i < 256).decode("utf-8", errors="replace")


class StreamDecoder:
    """Turn a stream of token ids into text deltas without emitting half-decoded characters.

    BPE tokens can split a multi-byte UTF-8 character; decoding them one at a time would
    leak U+FFFD replacement characters to the client. Decode the running sequence and hold
    back output while it ends in an incomplete character.
    """

    def __init__(self, tokenizer: Tokenizer):
        self.tok = tokenizer
        self.ids: list[int] = []
        self.emitted = ""

    def push(self, token_id: int) -> str:
        self.ids.append(token_id)
        text = self.tok.decode(self.ids)
        if text.endswith("�"):
            return ""
        delta, self.emitted = text[len(self.emitted) :], text
        return delta

    @property
    def text(self) -> str:
        return self.emitted
