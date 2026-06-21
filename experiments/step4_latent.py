"""STEP 4 (prototipo, fase A) — Via latente: AUTOENCODER stato <-> z.

Addestra l'autoencoder e misura la RICOSTRUZIONE: z deve decodificare allo stato
giusto (= la condizione di audit + base per la transizione latente). La fase B
(transizione z->z' e test multimodalità) arriva dopo, se la ricostruzione regge.

Run: python experiments/step4_latent.py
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
from tiny_reasoner.expr import render
from tiny_reasoner.model.latent import LatentAutoencoder

dev = "mps" if torch.backends.mps.is_available() else "cpu"
tok = CharTokenizer()
cfg = GenConfig(min_depth=2, max_depth=2, ops=("+", "-"))


def collect_states(n, seed):
    rng = random.Random(seed)
    states = set()
    for _ in range(n):
        node = gen_expr(rng, cfg)
        tr = random_trace(node, rng)
        states.add(render(node))
        for st in tr.steps:
            states.add(render(st.from_state))
            states.add(render(st.to_state))
    return list(states)


def make_batch(states):
    enc = [tok.encode(s) for s in states]
    di = [[tok.bos_id] + e for e in enc]
    lb = [e + [tok.eos_id] for e in enc]
    L = max(len(e) for e in enc)
    Ld = L + 1
    pad = lambda seqs, n, f: [x + [f] * (n - len(x)) for x in seqs]
    ea = [[True] * len(e) + [False] * (L - len(e)) for e in enc]
    da = [[True] * (len(e) + 1) + [False] * (Ld - len(e) - 1) for e in enc]
    return (torch.tensor(pad(enc, L, tok.pad_id)), torch.tensor(ea),
            torch.tensor(pad(di, Ld, tok.pad_id)), torch.tensor(da),
            torch.tensor(pad(lb, Ld, tok.pad_id)))


def main():
    states = collect_states(3000, 0)
    val = collect_states(400, 999)            # stati non visti (generalizzazione)
    val = [s for s in val if s not in set(states)][:300]
    max_len = max(len(tok.encode(s)) for s in states + val) + 2
    print(f"stati train {len(states)} | val(non visti) {len(val)} | max_len {max_len}")
    ae = LatentAutoencoder(tok.vocab_size, max_len, tok.pad_id, tok.bos_id, tok.eos_id,
                           d_model=128, d_latent=64, n_layers=3, n_heads=4).to(dev)
    print(f"params {sum(p.numel() for p in ae.parameters()) / 1e6:.2f}M | d_latent 64")
    opt = torch.optim.AdamW(ae.parameters(), lr=3e-4)
    lf = nn.CrossEntropyLoss(ignore_index=tok.pad_id)
    BS = 64

    def recon(sample):
        ae.eval()
        with torch.no_grad():
            enc, ea, di, da, lb = [x.to(dev) for x in make_batch(sample)]
            gen = ae.generate(ae.encode(enc, ea), max_len=max_len, device=dev)
        ae.train()
        return 100 * sum(tok.decode(g) == s for g, s in zip(gen, sample)) / len(sample)

    for ep in range(30):
        random.Random(ep).shuffle(states)
        t0, tot, nb = time.time(), 0.0, 0
        for i in range(0, len(states), BS):
            enc, ea, di, da, lb = [x.to(dev) for x in make_batch(states[i:i + BS])]
            loss = lf(ae(enc, ea, di, da).reshape(-1, tok.vocab_size), lb.reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        print(f"ep {ep + 1}/30 | loss {tot / nb:.4f} | recon-train {recon(states[:300]):.0f}% | "
              f"recon-val {recon(val):.0f}% | {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
