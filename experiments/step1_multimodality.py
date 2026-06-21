"""STEP 1 — Multimodalità: confronto one-shot / diffusion / AR sul formato edit_site.

Congela il risultato chiave: con la copia rimossa (formato edit) e il calcolo fatto
dal codice (tool), si isola la SCELTA del passo. Su 2 siti (multimodale) l'ordinamento
è AR > diffusion > one-shot (robusto su 3 seed). Vedi NOTES.md #17-#18.

Run:  python experiments/step1_multimodality.py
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
from tiny_reasoner.eval.metrics import _decode_chunk

dev = "mps" if torch.backends.mps.is_available() else "cpu"
tok = CharTokenizer()
cfg = GenConfig(min_depth=2, max_depth=2, ops=("+", "-"))
EPOCHS, BS = 20, 32
CLS = {"oneshot": OneShotRealizer, "diffusion": DiffusionRealizer, "ar": ARRealizer}


def data(n, seed):
    rng = random.Random(seed)
    return [random_trace(gen_expr(rng, cfg), rng) for _ in range(n)]


def batched(x, b):
    for i in range(0, len(x), b):
        yield x[i:i + b]


def run(realizer, seed):
    torch.manual_seed(seed)
    tr, va = data(2500, seed), data(400, seed + 1)
    tx, spec = build_edit_examples(tr, tok, "site")
    vx, _ = build_edit_examples(va, tok, "site")
    m = CLS[realizer](tok.vocab_size, spec.max_ctx, spec.chunk_len, tok.pad_id, tok.mask_id,
                      d_model=128, n_layers=4, n_heads=4).to(dev)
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
    m.eval(); bs = defaultdict(lambda: defaultdict(int))
    for i in range(0, len(vx), 64):
        sub = vx[i:i + 64]
        preds = m.realize([c for c, _ in sub], dev)
        for (cids, _), p in zip(sub, preds):
            prev = current_state_from_context(tok.decode(cids)); ns = len(reducible_sites(prev))
            bs[ns]["tot"] += 1
            ch = _decode_chunk(p, tok)
            if ch and check_edit(prev, ch, "site")[0]:
                bs[ns]["ok"] += 1
    return {k: (bs[k]["ok"], bs[k]["tot"]) for k in bs}


def main():
    agg = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for seed in [0, 1, 2]:
        for r in ["oneshot", "diffusion", "ar"]:
            t0 = time.time(); res = run(r, seed)
            for k, (ok, tot) in res.items():
                agg[r][k][0] += ok; agg[r][k][1] += tot
            line = " ".join(f"{k}siti {100 * ok / max(tot, 1):.0f}%" for k, (ok, tot) in sorted(res.items()))
            print(f"seed{seed} {r:9s}: {line}  ({time.time() - t0:.0f}s)", flush=True)
    print("\n=== AGGREGATO (3 seed) ===")
    for r in ["oneshot", "diffusion", "ar"]:
        line = " | ".join(f"{k} siti: {100 * agg[r][k][0] / max(agg[r][k][1], 1):.0f}%" for k in sorted(agg[r]))
        print(f"{r:9s}  {line}")


if __name__ == "__main__":
    main()
