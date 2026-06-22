"""SANITY discriminante: depth-1 mod-p one-shot ('a op b mod 97') è imparabile?
Stesso code-path dell'eval-arm (render prefisso, target 2 cifre, AR) ma DEPTH-1.
Se nemmeno questo (= il classico grokking di add modulare) impara → bug/under-train.
Se impara → il fallimento dell'eval-arm è la PROFONDITÀ/one-shot, non un bug.

Train/test SPLIT sulle coppie (a,b) → misura generalizzazione, non memorizzazione.
"""
import sys, time, random
import os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import torch, torch.nn as nn
from tiny_reasoner.tokenizer import CharTokenizer, MATH_CHARSET
from tiny_reasoner.encoding import EncodingSpec, collate_ar
from tiny_reasoner.model.ar import ARRealizer

dev = "mps" if torch.backends.mps.is_available() else "cpu"
tok = CharTokenizer(charset=list(MATH_CHARSET))
P = 97
OPS = ("+", "-")


def all_examples():
    ex = []
    for op in OPS:
        for a in range(P):
            for b in range(P):
                ans = (a + b) % P if op == "+" else (a - b) % P
                ctx = f"({op} {a} {b}) .\n"
                ex.append((tok.encode(ctx), tok.encode(f"{ans:02d}")))
    return ex


def batched(x, b):
    for i in range(0, len(x), b):
        yield x[i:i + b]


def acc(m, ex, spec):
    m.eval(); ok = 0
    for i in range(0, len(ex), 256):
        sub = ex[i:i + 256]
        preds = m.realize([c for c, _ in sub], dev)
        ok += sum(tok.decode(p) == tok.decode(t) for (c, t), p in zip(sub, preds))
    return 100 * ok / len(ex)


def main():
    rng = random.Random(0)
    ex = all_examples(); rng.shuffle(ex)
    n_tr = int(0.6 * len(ex))
    tr, te = ex[:n_tr], ex[n_tr:]
    max_ctx = max(len(c) for c, _ in ex)
    spec = EncodingSpec(max_ctx=max_ctx, chunk_len=2)
    print(f"depth-1 mod-{P} | train {len(tr)} test {len(te)} | max_ctx {max_ctx}", flush=True)
    m = ARRealizer(tok.vocab_size, spec.max_ctx, 2, tok.pad_id, tok.mask_id,
                   d_model=128, n_layers=4).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-2)
    lf = nn.CrossEntropyLoss(ignore_index=tok.pad_id)
    t0 = time.time()
    for ep in range(301):
        m.train(); random.Random(ep).shuffle(tr)
        for b in batched(tr, 128):
            inp, attn, tgt = [x.to(dev) for x in collate_ar(b, spec, tok)]
            loss = lf(m(inp, attn).reshape(-1, tok.vocab_size), tgt.reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
        if ep % 30 == 0 or ep == 300:
            print(f"  ep{ep:3d} ({time.time()-t0:.0f}s)  train {acc(m, tr, spec):5.1f}%  "
                  f"test {acc(m, te, spec):5.1f}%   (chance {100/P:.1f}%)", flush=True)


if __name__ == "__main__":
    main()
