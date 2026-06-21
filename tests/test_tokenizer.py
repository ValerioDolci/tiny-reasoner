import os
import random
import tempfile
import unittest

from tiny_reasoner.tokenizer import CharTokenizer
from tiny_reasoner.generator import GenConfig, gen_expr
from tiny_reasoner.reduction import random_trace
from tiny_reasoner.serialize import serialize_trace


class TestTokenizer(unittest.TestCase):
    def test_roundtrip(self):
        tok = CharTokenizer()
        s = "(+ 3 4) = 7 ; 7 ."
        self.assertEqual(tok.decode(tok.encode(s)), s)

    def test_special_ids(self):
        tok = CharTokenizer()
        self.assertEqual(tok.pad_id, 0)
        self.assertIsNotNone(tok.mask_id)
        ids = tok.encode("7", add_bos=True, add_eos=True)
        self.assertEqual(ids[0], tok.bos_id)
        self.assertEqual(ids[-1], tok.eos_id)
        self.assertEqual(tok.decode(ids), "7")              # speciali saltati
        self.assertIn("<bos>", tok.decode(ids, skip_special=False))

    def test_covers_full_traces(self):
        tok = CharTokenizer()
        rng = random.Random(0)
        cfg = GenConfig(min_depth=2, max_depth=4, ops=("+", "-", "*"))
        for _ in range(300):
            txt = serialize_trace(random_trace(gen_expr(rng, cfg), rng))
            self.assertEqual(tok.decode(tok.encode(txt)), txt)  # newline inclusi

    def test_out_of_vocab(self):
        with self.assertRaises(KeyError):
            CharTokenizer().encode("x")

    def test_small_vocab(self):
        tok = CharTokenizer()
        # 4 speciali + 10 cifre + 3 op + 7 strutturali (incl. '\n') = 24
        self.assertEqual(tok.vocab_size, 24)

    def test_save_load(self):
        tok = CharTokenizer()
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "tok.json")
            tok.save(p)
            tok2 = CharTokenizer.load(p)
        self.assertEqual(tok2.itos, tok.itos)
        self.assertEqual(tok2.encode("(+ 3 4)"), tok.encode("(+ 3 4)"))
        self.assertEqual(tok2.mask_id, tok.mask_id)

    def test_fit(self):
        tok = CharTokenizer.fit(["12 + 3", "45"])
        self.assertEqual(tok.decode(tok.encode("12 + 3")), "12 + 3")


if __name__ == "__main__":
    unittest.main()
