"""STEP 6 (via latente, fase C) — Transizione a DIFFUSION nel latente vs MSE.

Confronta la transizione z(stato)->z(stato_dopo) fatta con MSE (media, fase B) contro
un DDPM nel latente (campiona UNA moda). Domanda: il sampling alza il caso MULTIMODALE
(2 siti) dall'~1% della MSE verso il livello del deterministico? Vedi NOTES.md #23.

Run: python experiments/step6_latent_diffusion.py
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
from tiny_reasoner.model.latent import LatentAutoencoder, LatentDiffusion

dev = "mps" if torch.backends.mps.is_available() else "cpu"
tok = CharTokenizer()
cfg = GenConfig(min_depth=2, max_depth=2, ops=("+", "-"))


def valid_next(node):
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
        mods = []; cur = d
        for _ in range(layers - 1):
            mods += [nn.Linear(cur, hidden), nn.GELU()]; cur = hidden
        mods += [nn.Linear(cur, d)]
        self.net = nn.Sequential(*mods)

    def forward(self, z):
        return self.net(z)


def eval_transition(predict_fn, val_nodes, ae, max_len):
    zval = encode_states(ae, [render(n) for n in val_nodes])
    zpred = predict_fn(zval)
    decoded = []
    for i in range(0, len(zpred), 128):
        decoded += [tok.decode(g) for g in ae.generate(zpred[i:i + 128], max_len=max_len, device=dev)]
    bs = defaultdict(lambda: [0, 0])
    for n, dec in zip(val_nodes, decoded):
        ns = len(reducible_sites(n)); bs[ns][1] += 1
        if dec in valid_next(n):
            bs[ns][0] += 1
    return {ns: 100 * bs[ns][0] / max(bs[ns][1], 1) for ns in bs}, {ns: bs[ns][1] for ns in bs}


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
    d = zf.size(1)
    print(f"coppie {len(froms)} | d_latent {d} | addestro MSE + diffusion...", flush=True)

    # MSE
    trm = Transition(d).to(dev); o1 = torch.optim.AdamW(trm.parameters(), lr=1e-3); mse = nn.MSELoss()
    for ep in range(50):
        perm = torch.randperm(len(zf))
        for i in range(0, len(zf), 128):
            idx = perm[i:i + 128]
            loss = mse(trm(zf[idx]), zt[idx]); o1.zero_grad(); loss.backward(); o1.step()
    trm.eval()

    # diffusion
    dif = LatentDiffusion(d, T=100).to(dev); o2 = torch.optim.AdamW(dif.parameters(), lr=1e-3)
    for ep in range(120):
        perm = torch.randperm(len(zf))
        for i in range(0, len(zf), 256):
            idx = perm[i:i + 256]
            loss = dif.loss(zt[idx], zf[idx]); o2.zero_grad(); loss.backward(); o2.step()
    dif.eval()

    # val: mix 1-sito e 2-siti
    vrng = random.Random(777); val_nodes = []
    while len(val_nodes) < 600:
        n = gen_expr(vrng, cfg); trc = random_trace(n, vrng)
        for st in trc.steps:
            val_nodes.append(st.from_state)

    mse_acc, counts = eval_transition(lambda z: trm(z), val_nodes, ae, max_len)
    dif_acc, _ = eval_transition(lambda z: dif.sample(z), val_nodes, ae, max_len)
    print(f"\nVALIDITA prossimo-stato decodificato ({time.time()-t0:.0f}s):")
    print(f"{'metodo':18s} " + " ".join(f"{ns}siti(n={counts[ns]})" for ns in sorted(counts)))
    print(f"{'MSE (media)':18s} " + " ".join(f"{mse_acc[ns]:4.0f}%      " for ns in sorted(counts)))
    print(f"{'diffusion (sample)':18s} " + " ".join(f"{dif_acc[ns]:4.0f}%      " for ns in sorted(counts)))


if __name__ == "__main__":
    main()
