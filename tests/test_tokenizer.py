import io
import unittest
from contextlib import redirect_stdout

from nanoriver.tokenizer import NanoTokenizer, get_stats, merge


def make_tokenizer(text="abab abab abc\n" * 10, vocab_size=270):
    tok = NanoTokenizer()
    with redirect_stdout(io.StringIO()):
        tok.train(text, vocab_size=vocab_size)
    return tok


class TestTokenizer(unittest.TestCase):
    def test_get_stats(self):
        self.assertEqual(
            get_stats([97, 98, 97, 98]),
            {(97, 98): 2, (98, 97): 1},
        )

    def test_merge(self):
        self.assertEqual(
            merge([97, 98, 97, 98, 99], (97, 98), 256),
            [256, 256, 99],
        )

    def test_roundtrip(self):
        tok = make_tokenizer()
        for text in ("abab", "abc", "inconnu", "ete — cafe ☕"):
            self.assertEqual(tok.decode(tok.encode(text)), text)

    def test_vocab_size(self):
        tok = make_tokenizer()
        self.assertEqual(tok.vocab[256], b"ab")
        self.assertEqual(len(tok.vocab), 256 + len(tok.merges))
        self.assertLessEqual(len(tok.vocab), 270)


if __name__ == "__main__":
    unittest.main()
