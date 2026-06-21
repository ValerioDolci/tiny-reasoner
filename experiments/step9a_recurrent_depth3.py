"""STEP 9a — Core ricorsivo su task PIU DURO (depth 2-3) + sweep di R.

Domande: (1) R (iterazioni del blocco) aiuta DI PIU quando il problema e piu duro,
cioe quando ci sono piu siti validi (multimodalita maggiore)? (2) R ESTRAPOLA oltre
l'R di training (allenato a R=4, testato fino a R=16)? Validita divisa per n. siti.

Run: python experiments/step9a_recurrent_depth3.py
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
cfg = GenConfig(min_depth=2, max_depth=3, ops=("+", "-"))   # piu duro: depth 2-3
R_TRAIN = 4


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
    return bs


def main():
    t0 = time.time()
    rng = random.Random(0)
    tr = [random_trace(gen_expr(rng, cfg), rng) for _ in range(3000)]
    tx, spec = build_edit_examples(tr, tok, "site")
    vr = random.Random(1)
    va = [random_trace(gen_expr(vr, cfg), vr) for _ in range(500)]
    vx, _ = build_edit_examples(va, tok, "site")
    print(f"depth 2-3 | max_ctx {spec.max_ctx} chunk {spec.chunk_len} | train_ex {len(tx)} val_ex {len(vx)}", flush=True)

    torch.manual_seed(0)
    m = RecurrentRealizer(tok.vocab_size, spec.max_ctx, spec.chunk_len, tok.pad_id, tok.mask_id,
                          d_model=128, n_layers=2, n_heads=4, R=R_TRAIN).to(dev)
    print(f"core ricorsivo 2-layer x R={R_TRAIN} | params {sum(p.numel() for p in m.parameters())/1e6:.2f}M", flush=True)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4); lf = nn.CrossEntropyLoss(ignore_index=tok.pad_id)
    for ep in range(25):
        m.train(); random.Random(ep).shuffle(tx)
        for b in batched(tx, 32):
            inp, attn, tgt = [x.to(dev) for x in collate_ar(b, spec, tok)]
            loss = lf(m(inp, attn).reshape(-1, tok.vocab_size), tgt.reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()

    print(f"\nVALIDITA per n. siti, al variare di R a test-time ({time.time()-t0:.0f}s):", flush=True)
    # quanti siti compaiono nel val
    counts = None
    header_done = False
    rows = {}
    for R in [1, 2, 4, 8, 16]:
        m.R = R
        bs = by_sites(m, vx)
        if counts is None:
            counts = {k: bs[k][1] for k in sorted(bs)}
            print("n.siti(n):  " + "  ".join(f"{k}({counts[k]})" for k in sorted(counts)))
        rows[R] = {k: 100 * bs[k][0] / max(bs[k][1], 1) for k in sorted(bs)}
        line = "  ".join(f"{rows[R].get(k, 0):3.0f}%" for k in sorted(counts))
        print(f"R={R:<3d}      {line}", flush=True)


if __name__ == "__main__":
    main()
