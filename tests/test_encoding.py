import random
import unittest

from tiny_reasoner.tokenizer import CharTokenizer
from tiny_reasoner.encoding import split_chunks, build_examples, collate
from tiny_reasoner.generator import GenConfig, gen_expr
from tiny_reasoner.reduction import random_trace
from tiny_reasoner.serialize import serialize_trace


class TestEncoding(unittest.TestCase):
    def test_split_and_build(self):
        tok = CharTokenizer()
        text = "(+ 3 4) .\n(+ 3 4) = 7 ; 7 ."
        chunks = split_chunks(text)
        self.assertEqual(len(chunks), 2)
        ex, spec = build_examples([text], tok)
        self.assertEqual(len(ex), 1)              # 1 passo da predire
        cids, tids = ex[0]
        self.assertEqual(tok.decode(cids), "(+ 3 4) .\n")   # contesto = iniziale + newline
        self.assertEqual(tok.decode(tids), "(+ 3 4) = 7 ; 7 .")

    def test_collate_shapes_and_mask(self):
        tok = CharTokenizer()
        rng = random.Random(0)
        cfg = GenConfig(min_depth=2, max_depth=3, ops=("+", "-"))
        texts = [serialize_trace(random_trace(gen_expr(rng, cfg), rng)) for _ in range(20)]
        ex, spec = build_examples(texts, tok)
        inp, attn, tgt = collate(ex[:5], spec, tok)
        S = spec.max_ctx + spec.chunk_len
        self.assertEqual(inp.shape, (5, S))
        self.assertEqual(attn.shape, (5, S))
        self.assertEqual(tgt.shape, (5, spec.chunk_len))
        # il blocco di mask è presente e attendibile
        self.assertTrue((inp[:, spec.max_ctx:] == tok.mask_id).all())
        self.assertTrue(attn[:, spec.max_ctx:].all())


if __name__ == "__main__":
    unittest.main()
