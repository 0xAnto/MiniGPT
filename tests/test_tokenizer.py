import unittest

from GPT.tokenizer import BPETokenizer, CharTokenizer, build_tokenizer


class TestTokenizers(unittest.TestCase):
    def test_char_tokenizer_round_trip(self):
        text = "banana bandana"
        tokenizer = CharTokenizer(text)
        encoded = tokenizer.encode(text)
        decoded = tokenizer.decode(encoded)
        self.assertEqual(decoded, text)
        self.assertEqual(tokenizer.vocab_size, len(set(text)))

    def test_bpe_tokenizer_round_trip(self):
        text = "banana bandana banana bandana"
        tokenizer = BPETokenizer(text, vocab_size=32)
        encoded = tokenizer.encode(text)
        decoded = tokenizer.decode(encoded)
        self.assertEqual(decoded, text)

    def test_bpe_uses_fewer_tokens_than_char(self):
        text = ("hello hello hello world world world ") * 5
        char_tok = CharTokenizer(text)
        bpe_tok = BPETokenizer(text, vocab_size=64)

        char_ids = char_tok.encode(text)
        bpe_ids = bpe_tok.encode(text)

        self.assertLess(len(bpe_ids), len(char_ids))

    def test_build_tokenizer_factory(self):
        text = "abc abc abc"
        char_tok = build_tokenizer(text, tokenizer_type="char")
        bpe_tok = build_tokenizer(text, tokenizer_type="bpe", bpe_vocab_size=32)
        self.assertIsInstance(char_tok, CharTokenizer)
        self.assertIsInstance(bpe_tok, BPETokenizer)


if __name__ == "__main__":
    unittest.main()
