"""STEP 2 — Tool-use neuro-simbolico: calcolatrice (codice) + genera-verifica-riprova.

Dimostra che con la VERIFICA (tool = check_edit) + RETRY, l'accuratezza END-TO-END
(problema intero risolto) sale verso il 100% anche con un modello imperfetto. Il calcolo
aritmetico è già 100% (lo fa il codice/calcolatrice, non il modello). Vedi NOTES.md #19.

Run: python experiments/step2_tooluse.py
"""
import os
import sys
import random
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn

from tiny_reasoner.tokenizer import CharTokenizer
from tiny_reasoner.generator import GenConfig, gen_expr
from tiny_reasoner.reduction import random_trace
from tiny_reasoner.encoding import build_edit_examples, collate, collate_diffusion, collate_ar
from tiny_reasoner.model.oneshot import OneShotRealizer
from tiny_reasoner.model.diffusion import DiffusionRealizer
from tiny_reasoner.model.ar import ARRealizer
from tiny_reasoner.eval.metrics import rollout_retry
from tiny_reasoner.expr import evaluate

dev = "mps" if torch.backends.mps.is_available() else "cpu"
tok = CharTokenizer()
cfg = GenConfig(min_depth=2, max_depth=2, ops=("+", "-"))
EPOCHS, BS, SEED = 20, 32, 0
CLS = {"oneshot": OneShotRealizer, "diffusion": DiffusionRealizer, "ar": ARRealizer}


def data(n, seed):
    rng = random.Random(seed)
    return [random_trace(gen_expr(rng, cfg), rng) for _ in range(n)]


def batched(x, b):
    for i in range(0, len(x), b):
        yield x[i:i + b]


def train(realizer, seed):
    torch.manual_seed(seed)
    tx, spec = build_edit_examples(data(2500, seed), tok, "site")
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
    m.eval()
    return m


def main():
    val = [gen_expr(random.Random(1000 + i), cfg) for i in range(200)]
    ans = [evaluate(n) for n in val]
    RET = [1, 2, 4, 8]
    print("END-TO-END final-answer accuracy (200 problemi) vs n. RETRY (tool = calcolatrice + verifica)")
    print("retry=1 e greedy (baseline senza retry); retry>1 usa campionamento temp 0.7\n")
    print(f"{'modello':10s} " + "  ".join(f"retry={r}" for r in RET))
    for r in ["oneshot", "diffusion", "ar"]:
        t0 = time.time(); m = train(r, SEED)
        accs = []
        for ret in RET:
            temp = 0.0 if ret == 1 else 0.7
            accs.append(rollout_retry(m, val, ans, tok, dev, retries=ret, temperature=temp))
        print(f"{r:10s} " + "  ".join(f"{100 * a:4.0f}% " for a in accs) + f" ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
