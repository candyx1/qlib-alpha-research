from __future__ import annotations

import json
from pathlib import Path


SPECIAL_TOKENS = ["<PAD>", "<BOS>", "<EOS>"]


class FormulaTokenizer:
    def __init__(self, vocab: list[str]):
        self.vocab = list(vocab)
        self.stoi = {token: i for i, token in enumerate(self.vocab)}
        self.itos = {i: token for token, i in self.stoi.items()}
        self.pad_id = self.stoi["<PAD>"]
        self.bos_id = self.stoi["<BOS>"]
        self.eos_id = self.stoi["<EOS>"]

    @classmethod
    def build(cls, texts: list[str]) -> "FormulaTokenizer":
        chars = sorted({ch for text in texts for ch in text})
        return cls([*SPECIAL_TOKENS, *chars])

    @classmethod
    def load(cls, path: str | Path) -> "FormulaTokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data["vocab"])

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"vocab": self.vocab}, indent=2), encoding="utf-8")

    def encode(self, text: str, add_bos: bool = True, add_eos: bool = True) -> list[int]:
        ids = []
        if add_bos:
            ids.append(self.bos_id)
        for ch in text:
            if ch not in self.stoi:
                raise ValueError(f"Character {ch!r} is not in tokenizer vocabulary.")
            ids.append(self.stoi[ch])
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: list[int]) -> str:
        chars = []
        for idx in ids:
            if idx in {self.pad_id, self.bos_id}:
                continue
            if idx == self.eos_id:
                break
            chars.append(self.itos[int(idx)])
        return "".join(chars)
