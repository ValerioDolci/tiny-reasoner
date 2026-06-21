"""STEP 5 (via latente, fase B) — Transizione latente MSE + test MULTIMODALITA.

Autoencoder (addestrato) + transizione z(stato) -> z(stato_dopo) con loss MSE.
Test: il decode della z predetta e un prossimo-stato VALIDO? Diviso per numero di siti
del prossimo passo: deterministico (1 sito) vs multimodale (2 siti).

IPOTESI: il caso multimodale CADE — con 2 prossimi-stati validi, la MSE predice la
MEDIA dei due z (regression-to-mean), che decodifica in qualcosa di non valido. Se
confermato, motiva la transizione a DIFFUSION nel latente (fase C).

Run: python experiments/step5_latent_transition.py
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
from tiny_reasoner.reduction import random_trace, reducible_sites, get_at, set_at
from tiny_reasoner.expr import render, OPS
from tiny_reasoner.model.latent import LatentAutoencoder

dev = "mps" if torch.backends.mps.is_available() else "cpu"
tok = CharTokenizer()
cfg = GenConfig(min_depth=2, max_depth=2, ops=("+", "-"))


def valid_next(node):
    """Insieme dei prossimi-stati validi (applicando UNA riduzione qualsiasi)."""
    out = set()
    for s in reducible_sites(node):
        op, a, b = get_at(node, s)
        out.add(render(set_at(node, s, OPS[op](a, b))))
    return out


def collect_states(n, seed):
    rng = random.Random(seed)
    st = set()
    for _ in range(n):
        node = gen_expr(rng, cfg); tr = random_trace(node, rng)
        st.add(render(node))
        for s in tr.steps:
            st.add(render(s.from_state)); st.add(render(s.to_state))
    return list(st)


def ae_batch(states, pad):
    enc = [tok.encode(s) for s in states]
    di = [[tok.bos_id] + e for e in enc]
    lb = [e + [tok.eos_id] for e in enc]
    L = max(len(e) for e in enc); Ld = L + 1
    P = lambda q, n, f: [x + [f] * (n - len(x)) for x in q]
    ea = [[True] * len(e) + [False] * (L - len(e)) for e in enc]
    da = [[True] * (len(e) + 1) + [False] * (Ld - len(e) - 1) for e in enc]
    return (torch.tensor(P(enc, L, pad)), torch.tensor(ea),
            torch.tensor(P(di, Ld, pad)), torch.tensor(da), torch.tensor(P(lb, Ld, pad)))


def train_ae(max_len, epochs=25):
    states = collect_states(3000, 0)
    ae = LatentAutoencoder(tok.vocab_size, max_len, tok.pad_id, tok.bos_id, tok.eos_id,
                           d_model=128, d_latent=64, n_layers=3, n_heads=4).to(dev)
    opt = torch.optim.AdamW(ae.parameters(), lr=3e-4)
    lf = nn.CrossEntropyLoss(ignore_index=tok.pad_id)
    for ep in range(epochs):
        ae.train(); random.Random(ep).shuffle(states)
        for i in range(0, len(states), 64):
            enc, ea, di, da, lb = [x.to(dev) for x in ae_batch(states[i:i + 64], tok.pad_id)]
            loss = lf(ae(enc, ea, di, da).reshape(-1, tok.vocab_size), lb.reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
    ae.eval()
    return ae


def encode_states(ae, strings, bs=128):
    zs = []
    for i in range(0, len(strings), bs):
        b = strings[i:i + bs]
        enc = [tok.encode(s) for s in b]; L = max(len(e) for e in enc)
        encT = torch.tensor([e + [tok.pad_id] * (L - len(e)) for e in enc]).to(dev)
        ea = torch.tensor([[True] * len(e) + [False] * (L - len(e)) for e in enc]).to(dev)
        with torch.no_grad():
            zs.append(ae.encode(encT, ea))
    return torch.cat(zs)


class Transition(nn.Module):
    def __init__(self, d, hidden=256, layers=4):
        super().__init__()
        mods = []
        cur = d
        for _ in range(layers - 1):
            mods += [nn.Linear(cur, hidden), nn.GELU()]; cur = hidden
        mods += [nn.Linear(cur, d)]
        self.net = nn.Sequential(*mods)

    def forward(self, z):
        return self.net(z)


def main():
    t0 = time.time()
    max_len = max(len(tok.encode(s)) for s in collect_states(3000, 0)) + 2
    print(f"max_len {max_len} | addestro autoencoder...", flush=True)
    ae = train_ae(max_len)

    rng = random.Random(0); froms, tos = [], []
    for _ in range(3000):
        node = gen_expr(rng, cfg); tr = random_trace(node, rng)
        for st in tr.steps:
            froms.append(render(st.from_state)); tos.append(render(st.to_state))
    zf = encode_states(ae, froms); zt = encode_states(ae, tos)
    print(f"coppie transizione {len(froms)} | d_latent {zf.size(1)} | addestro transizione MSE...", flush=True)

    trm = Transition(zf.size(1)).to(dev)
    opt = torch.optim.AdamW(trm.parameters(), lr=1e-3); mse = nn.MSELoss()
    for ep in range(50):
        perm = torch.randperm(len(zf))
        for i in range(0, len(zf), 128):
            idx = perm[i:i + 128]
            loss = mse(trm(zf[idx]), zt[idx]); opt.zero_grad(); loss.backward(); opt.step()
    trm.eval()

    # val: MIX di stati 2-siti (iniziali) e 1-sito (intermedi delle tracce)
    vrng = random.Random(777); val_nodes = []
    while len(val_nodes) < 600:
        n = gen_expr(vrng, cfg); trc = random_trace(n, vrng)
        for st in trc.steps:
            val_nodes.append(st.from_state)
    vstr = [render(n) for n in val_nodes]
    with torch.no_grad():
        zpred = trm(encode_states(ae, vstr))
    decoded = []
    for i in range(0, len(zpred), 128):
        decoded += [tok.decode(g) for g in ae.generate(zpred[i:i + 128], max_len=max_len, device=dev)]

    bs = defaultdict(lambda: [0, 0])
    ex2 = None
    for n, dec in zip(val_nodes, decoded):
        ns = len(reducible_sites(n)); bs[ns][1] += 1
        if dec in valid_next(n):
            bs[ns][0] += 1
        elif ns == 2 and ex2 is None:
            ex2 = (render(n), sorted(valid_next(n)), dec)
    print(f"\nTRANSIZIONE LATENTE MSE — validita del prossimo-stato DECODIFICATO ({time.time()-t0:.0f}s):")
    for ns in sorted(bs):
        print(f"  {ns} siti (n={bs[ns][1]}): {100 * bs[ns][0] / max(bs[ns][1], 1):.0f}% valido")
    if ex2:
        print(f"\nesempio 2-siti (multimodale):\n  stato      : {ex2[0]}\n  validi     : {ex2[1]}\n  decodificato: {ex2[2]!r}")


if __name__ == "__main__":
    main()
