import numpy as np


class CharTokenizer:
    """Character-level tokenizer. Maps each unique character to an integer."""

    def __init__(self, text: str):
        chars = sorted(set(text))
        self.char_to_idx = {ch: i for i, ch in enumerate(chars)}
        self.idx_to_char = {i: ch for i, ch in enumerate(chars)}

    @property
    def vocab_size(self) -> int:
        return len(self.char_to_idx)

    def encode(self, text: str) -> np.ndarray:
        return np.array([self.char_to_idx[ch] for ch in text], dtype=np.int64)

    def decode(self, ids) -> str:
        return "".join(self.idx_to_char[int(i)] for i in ids)
