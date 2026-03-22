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


class BPETokenizer:
    """Simple BPE tokenizer trained directly on character sequences."""

    unk_token = "<UNK>"

    def __init__(self, text: str, vocab_size: int = 256, min_pair_freq: int = 2):
        if vocab_size < 2:
            raise ValueError("vocab_size must be at least 2")
        if min_pair_freq < 1:
            raise ValueError("min_pair_freq must be at least 1")

        self.min_pair_freq = min_pair_freq
        self.base_chars = sorted(set(text))
        self.merges = []

        tokens = list(self.base_chars)
        if self.unk_token in tokens:
            raise ValueError("Training text contains reserved token <UNK>")
        self.vocab = [self.unk_token] + tokens

        corpus_tokens = [ch if ch in self.base_chars else self.unk_token for ch in text]

        while len(self.vocab) < vocab_size:
            pair_counts = self._count_pairs(corpus_tokens)
            if not pair_counts:
                break

            best_pair, best_count = min(
                pair_counts.items(),
                key=lambda item: (-item[1], item[0]),
            )
            if best_count < self.min_pair_freq:
                break

            merged = best_pair[0] + best_pair[1]
            self.merges.append(best_pair)
            self.vocab.append(merged)
            corpus_tokens = self._apply_single_merge(corpus_tokens, best_pair, merged)

        self.token_to_idx = {token: i for i, token in enumerate(self.vocab)}
        self.idx_to_token = {i: token for i, token in enumerate(self.vocab)}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def encode(self, text: str) -> np.ndarray:
        tokens = [ch if ch in self.base_chars else self.unk_token for ch in text]
        for pair in self.merges:
            merged = pair[0] + pair[1]
            tokens = self._apply_single_merge(tokens, pair, merged)
        ids = [self.token_to_idx.get(token, self.token_to_idx[self.unk_token]) for token in tokens]
        return np.array(ids, dtype=np.int64)

    def decode(self, ids) -> str:
        pieces = []
        for i in ids:
            token = self.idx_to_token[int(i)]
            if token == self.unk_token:
                pieces.append("?")
            else:
                pieces.append(token)
        return "".join(pieces)

    @staticmethod
    def _count_pairs(tokens):
        counts = {}
        for i in range(len(tokens) - 1):
            pair = (tokens[i], tokens[i + 1])
            counts[pair] = counts.get(pair, 0) + 1
        return counts

    @staticmethod
    def _apply_single_merge(tokens, pair, merged_token):
        merged = []
        i = 0
        while i < len(tokens):
            if i + 1 < len(tokens) and tokens[i] == pair[0] and tokens[i + 1] == pair[1]:
                merged.append(merged_token)
                i += 2
            else:
                merged.append(tokens[i])
                i += 1
        return merged


def build_tokenizer(
    text: str,
    tokenizer_type: str = "char",
    bpe_vocab_size: int = 256,
    bpe_min_pair_freq: int = 2,
):
    tokenizer_key = tokenizer_type.lower()
    if tokenizer_key == "char":
        return CharTokenizer(text)
    if tokenizer_key == "bpe":
        return BPETokenizer(
            text=text,
            vocab_size=bpe_vocab_size,
            min_pair_freq=bpe_min_pair_freq,
        )
    raise ValueError(f"Unsupported tokenizer_type: {tokenizer_type}")
