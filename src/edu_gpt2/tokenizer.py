"""A small deterministic character-level tokenizer for educational use."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable


class CharTokenizer:
    """Map characters to integer IDs with explicit unknown and end markers.

    The tokenizer is intentionally simple. It exposes the same conceptual
    operations as a production tokenizer—encode, decode, and vocabulary
    lookup—without hiding the mechanics behind a third-party library.
    """

    UNK = "<unk>"
    EOS = "<eos>"

    def __init__(self, vocabulary: Iterable[str]):
        chars = list(vocabulary)
        if self.UNK in chars or self.EOS in chars:
            raise ValueError("Vocabulary must not contain reserved special tokens")
        if len(set(chars)) != len(chars):
            raise ValueError("Vocabulary contains duplicate symbols")
        self.itos = [self.UNK, self.EOS, *chars]
        self.stoi = {symbol: index for index, symbol in enumerate(self.itos)}

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        if not text:
            raise ValueError("Cannot build a tokenizer from empty text")
        return cls(sorted(set(text)))

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    @property
    def unk_id(self) -> int:
        return self.stoi[self.UNK]

    @property
    def eos_id(self) -> int:
        return self.stoi[self.EOS]

    def encode(self, text: str, add_eos: bool = False) -> list[int]:
        ids = [self.stoi.get(symbol, self.unk_id) for symbol in text]
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: Iterable[int], skip_special_tokens: bool = True) -> str:
        symbols: list[str] = []
        for token_id in ids:
            if not 0 <= int(token_id) < self.vocab_size:
                raise ValueError(f"Token ID {token_id} is outside vocabulary range")
            symbol = self.itos[int(token_id)]
            if skip_special_tokens and symbol == self.EOS:
                continue
            symbols.append("?" if symbol == self.UNK else symbol)
        return "".join(symbols)

    def to_dict(self) -> dict[str, list[str]]:
        return {"itos": self.itos}

    @classmethod
    def from_dict(cls, payload: dict[str, list[str]]) -> "CharTokenizer":
        itos = payload.get("itos")
        if not isinstance(itos, list) or itos[:2] != [cls.UNK, cls.EOS]:
            raise ValueError("Invalid tokenizer payload")
        return cls(itos[2:])

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "CharTokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(payload)
