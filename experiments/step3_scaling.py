"""STEP 3 — Scaling: come evolvono MULTIMODALITA e AUTONOMIA col size del modello.

Per ogni (architettura, size) misura:
- validita sul caso MULTIMODALE (2 siti) — il segnale dell ipotesi centrale;
- AUTONOMIA end-to-end = quanto risolve il modello DA SOLO (retry=1, greedy) e con
  qualche retry (retry=8), SENZA fallback deterministico (= capacita vera del modello).

Domanda: scalando, l ordinamento AR > diffusion > one-shot regge o si comprime? E
l autonomia sale verso livelli "utili"? Vedi NOTES.md #18-#20.

Run: python experiments/step3_scaling.py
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
from tiny_reasoner.encoding import build_edit_examples, collate, collate_diffusion, collate_ar
from tiny_reasoner.serialize import check_edit, current_state_from_context
from tiny_reasoner.model.oneshot import OneShotRealizer
from tiny_reasoner.model.diffusion import DiffusionRealizer
from tiny_reasoner.model.ar import ARRealizer
from tiny_reasoner.eval.metrics import rollout_retry, _decode_chunk
from tiny_reasoner.expr import evaluate

dev = "mps" if torch.backends.mps.is_available() else "cpu"
tok = CharTokenizer()
cfg = GenConfig(min_depth=2, max_depth=2, ops=("+", "-"))
EPOCHS, BS, SEED, NVAL = 25, 32, 0, 150
CLS = {"oneshot": OneShotRealizer, "diffusion": DiffusionRealizer, "ar": ARRealizer}
SIZES = {"small(d128/4L)": (128, 4), "medium(d256/6L)": (256, 6)}


def data(n, seed):
    rng = random.Random(seed)
    return [random_trace(gen_expr(rng, cfg), rng) for _ in range(n)]


def batched(x, b):
    for i in range(0, len(x), b):
        yield x[i:i + b]


def train(realizer, dm, nl, seed):
    torch.manual_seed(seed)
    tx, spec = build_edit_examples(data(2500, seed), tok, "site")
    m = CLS[realizer](tok.vocab_size, spec.max_ctx, spec.chunk_len, tok.pad_id, tok.mask_id,
                      d_model=dm, n_layers=nl, n_heads=4).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4)
    lf = nn.CrossEntropyLoss(ignore_index=tok.pad_id)
    crng = random.Random(seed + 7)

    def mb(b):
        if realizer == "diffusion":
            return collate_diffusion(b, spec, tok, crng)
        if realizer == "ar":
            return collate_ar(b, spec, tok)
        return collate(b, spec, tok)

    for ep in range(EPOCHS):
        m.train(); random.Random(ep).shuffle(tx)
        for b in batched(tx, BS):
            inp, attn, tgt = mb(b)
            inp, attn, tgt = inp.to(dev), attn.to(dev), tgt.to(dev)
            loss = lf(m(inp, attn).reshape(-1, tok.vocab_size), tgt.reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    return m, spec


def metrics(m, spec):
    va_ex, _ = build_edit_examples(data(NVAL, SEED + 1), tok, "site")
    bs = defaultdict(lambda: [0, 0])
    for i in range(0, len(va_ex), 64):
        sub = va_ex[i:i + 64]
        preds = m.realize([c for c, _ in sub], dev)
        for (cids, _), p in zip(sub, preds):
            prev = current_state_from_context(tok.decode(cids)); ns = len(reducible_sites(prev))
            bs[ns][1] += 1
            ch = _decode_chunk(p, tok)
            if ch and check_edit(prev, ch, "site")[0]:
                bs[ns][0] += 1
    two = 100 * bs[2][0] / max(bs[2][1], 1)
    nodes = [gen_expr(random.Random(2000 + i), cfg) for i in range(NVAL)]
    ans = [evaluate(n) for n in nodes]
    auto1 = 100 * rollout_retry(m, nodes, ans, tok, dev, retries=1, temperature=0.0)
    auto8 = 100 * rollout_retry(m, nodes, ans, tok, dev, retries=8, temperature=0.7)
    return two, auto1, auto8


def main():
    print(f"SCALING (25 epoche, seed 0). Colonne: multimodale-2siti | autonomia retry=1 | autonomia retry=8\n")
    for sname, (dm, nl) in SIZES.items():
        print(f"--- size {sname} ---")
        for r in ["oneshot", "diffusion", "ar"]:
            t0 = time.time()
            m, spec = train(r, dm, nl, SEED)
            npar = sum(p.numel() for p in m.parameters()) / 1e6
            two, a1, a8 = metrics(m, spec)
            print(f"  {r:10s} ({npar:.1f}M): 2siti {two:4.0f}% | autonomia r1 {a1:4.0f}% | r8 {a8:4.0f}%  ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
