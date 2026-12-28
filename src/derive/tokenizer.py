"""Exact character + special-tag tokenizer for Countdown arithmetic reasoning.

Single-digit tokenization avoids BPE multi-digit splitting quirks (e.g. '172' vs '17'+'2'),
allowing compact 1M-20M parameter Transformers to learn exact arithmetic cleanly.
"""

from __future__ import annotations

SPECIAL_TOKENS: tuple[str, ...] = (
    "<pad>",
    "<bos>",
    "<eos>",
    "<think>",
    "</think>",
    "<answer>",
    "</answer>",
)

BASE_CHARS: tuple[str, ...] = (
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    "+", "-", "*", "/", "(", ")", "=", "!", ",", ";", ":", " ", "\n",
    "N", "T", "?", ".",
)

VOCAB: tuple[str, ...] = SPECIAL_TOKENS + BASE_CHARS


class MathTokenizer:
    """Deterministic greedy tokenizer supporting atomic special tags and single-digit math."""

    def __init__(self) -> None:
        self.id_to_token: list[str] = list(VOCAB)
        self.token_to_id: dict[str, int] = {tok: i for i, tok in enumerate(self.id_to_token)}
        # Sort special tags longest-first for greedy prefix matching
        self._special_sorted = sorted(SPECIAL_TOKENS, key=len, reverse=True)

        self.pad_id = self.token_to_id["<pad>"]
        self.bos_id = self.token_to_id["<bos>"]
        self.eos_id = self.token_to_id["<eos>"]
        self.think_start_id = self.token_to_id["<think>"]
        self.think_end_id = self.token_to_id["</think>"]
        self.answer_start_id = self.token_to_id["<answer>"]
        self.answer_end_id = self.token_to_id["</answer>"]

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_token)

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids: list[int] = []
        if add_bos:
            ids.append(self.bos_id)

        i = 0
        n = len(text)
        while i < n:
            matched_special = False
            if text[i] == "<":
                for tag in self._special_sorted:
                    if text.startswith(tag, i):
                        ids.append(self.token_to_id[tag])
                        i += len(tag)
                        matched_special = True
                        break
            if matched_special:
                continue

            ch = text[i]
            if ch not in self.token_to_id:
                raise ValueError(f"Unsupported character {ch!r} in text: {text!r}")
            ids.append(self.token_to_id[ch])
            i += 1

        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: list[int], skip_special: bool = False) -> str:
        out: list[str] = []
        skip_set = {self.pad_id, self.bos_id, self.eos_id} if skip_special else set()
        for idx in ids:
            if idx in skip_set:
                continue
            if 0 <= idx < len(self.id_to_token):
                out.append(self.id_to_token[idx])
        return "".join(out)
