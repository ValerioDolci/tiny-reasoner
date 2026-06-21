"""STEP 8 — Core RICORSIVO (recurrent-depth): blocco condiviso iterato R volte.

Idea originale di Valerio (stile Huginn/Ouro). Test: a parità di POCHI parametri
(1 blocco da 2 layer iterato R volte), regge sul multimodale? E aumentare R a
TEST-TIME aiuta? Confronto col baseline AR standard (4 layer indipendenti, ~68% su 2 siti).

Run: python experiments/step8_recurrent.py
"""
import os
import sys
import random
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn

from tiny_reasoner.tokenizer import CharTokenizer
from tiny_reasoner.generator import GenConfig, gen_expr
from tiny_reasoner.reduction import random_trace, reducible_sites
from tiny_reasoner.encoding import build_edit_examples, collate_ar
from tiny_reasoner.serialize import check_edit, current_state_from_context
from tiny_reasoner.eval.metrics import _decode_chunk
from tiny_reasoner.model.recurrent import RecurrentRealizer

dev = "mps" if torch.backends.mps.is_available() else "cpu"
tok = CharTokenizer()
cfg = GenConfig(min_depth=2, max_depth=2, ops=("+", "-"))


def batched(x, b):
    for i in range(0, len(x), b):
        yield x[i:i + b]


def by_sites(m, val_ex):
    m.eval(); bs = defaultdict(lambda: [0, 0])
    for i in range(0, len(val_ex), 64):
        sub = val_ex[i:i + 64]
        preds = m.realize([c for c, _ in sub], dev)
        for (cids, _), p in zip(sub, preds):
            prev = current_state_from_context(tok.decode(cids)); ns = len(reducible_sites(prev))
            bs[ns][1] += 1
            ch = _decode_chunk(p, tok)
            if ch and check_edit(prev, ch, "site")[0]:
                bs[ns][0] += 1
    return {ns: 100 * bs[ns][0] / max(bs[ns][1], 1) for ns in bs}


def main():
    t0 = time.time()
    rng = random.Random(0)
    tr = [random_trace(gen_expr(rng, cfg), rng) for _ in range(2500)]
    tx, spec = build_edit_examples(tr, tok, "site")
    vr = random.Random(1)
    va = [random_trace(gen_expr(vr, cfg), vr) for _ in range(400)]
    vx, _ = build_edit_examples(va, tok, "site")

    torch.manual_seed(0)
    m = RecurrentRealizer(tok.vocab_size, spec.max_ctx, spec.chunk_len, tok.pad_id, tok.mask_id,
                          d_model=128, n_layers=2, n_heads=4, R=4).to(dev)
    npar = sum(p.numel() for p in m.parameters()) / 1e6
    print(f"core ricorsivo: 2-layer block iterato R=4 in training | params {npar:.2f}M "
          f"(baseline AR = 4 layer ~0.85M)", flush=True)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4); lf = nn.CrossEntropyLoss(ignore_index=tok.pad_id)
    for ep in range(20):
        m.train(); random.Random(ep).shuffle(tx)
        for b in batched(tx, 32):
            inp, attn, tgt = [x.to(dev) for x in collate_ar(b, spec, tok)]
            loss = lf(m(inp, attn).reshape(-1, tok.vocab_size), tgt.reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()

    print(f"\nVALIDITA al variare di R a TEST-TIME ({time.time()-t0:.0f}s):")
    print(f"{'test-R':8s} 1-sito  2-siti(multimodale)")
    for test_R in [1, 2, 4, 8]:
        m.R = test_R
        acc = by_sites(m, vx)
        print(f"R={test_R:<6d} {acc.get(1, 0):4.0f}%   {acc.get(2, 0):4.0f}%", flush=True)


if __name__ == "__main__":
    main()
