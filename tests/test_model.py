import random
import unittest

import torch
import torch.nn as nn

from tiny_reasoner.tokenizer import CharTokenizer
from tiny_reasoner.encoding import build_examples, collate
from tiny_reasoner.model.oneshot import OneShotRealizer
from tiny_reasoner.generator import GenConfig, gen_expr
from tiny_reasoner.reduction import random_trace
from tiny_reasoner.serialize import serialize_trace


def _data(n=8):
    rng = random.Random(0)
    cfg = GenConfig(min_depth=2, max_depth=2, ops=("+", "-"))
    texts = [serialize_trace(random_trace(gen_expr(rng, cfg), rng)) for _ in range(n)]
    tok = CharTokenizer()
    ex, spec = build_examples(texts, tok)
    return tok, ex, spec


class TestModel(unittest.TestCase):
    def test_forward_shape(self):
        tok, ex, spec = _data()
        m = OneShotRealizer(tok.vocab_size, spec.max_ctx, spec.chunk_len,
                            tok.pad_id, tok.mask_id, d_model=32, n_layers=1, n_heads=2)
        inp, attn, tgt = collate(ex[:4], spec, tok)
        out = m(inp, attn)
        self.assertEqual(out.shape, (4, spec.chunk_len, tok.vocab_size))

    def test_overfits_batch(self):
        torch.manual_seed(0)
        tok, ex, spec = _data()
        m = OneShotRealizer(tok.vocab_size, spec.max_ctx, spec.chunk_len,
                            tok.pad_id, tok.mask_id, d_model=64, n_layers=2,
                            n_heads=2, dropout=0.0)
        inp, attn, tgt = collate(ex, spec, tok)
        opt = torch.optim.AdamW(m.parameters(), lr=2e-3)
        lf = nn.CrossEntropyLoss(ignore_index=tok.pad_id)
        first = last = None
        for k in range(200):
            out = m(inp, attn)
            loss = lf(out.reshape(-1, out.size(-1)), tgt.reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
            if k == 0:
                first = loss.item()
            last = loss.item()
        self.assertLess(last, first * 0.4)   # il modello impara (overfit del batch)

    def test_realize_runs(self):
        tok, ex, spec = _data()
        m = OneShotRealizer(tok.vocab_size, spec.max_ctx, spec.chunk_len,
                            tok.pad_id, tok.mask_id, d_model=32, n_layers=1, n_heads=2)
        out = m.realize([ex[0][0], ex[1][0]], "cpu")
        self.assertEqual(len(out), 2)
        self.assertEqual(len(out[0]), spec.chunk_len)


if __name__ == "__main__":
    unittest.main()
