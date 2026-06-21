"""STEP 7 (via latente, fase A/VQ) — Latente DISCRETO (product-VQ) + transizione sui codici.

Idea (LatPlan-style): autoencoder con collo DISCRETO → ogni stato = M codici. La
transizione predice i codici del prossimo stato in modo AUTOREGRESSIVO+categorico
(commit a UNA moda, niente regression-to-mean) e il decode dai codici 'snappa' a stati
validi (niente fragilità). Test: alza il 32%(1sito)/0%(2siti) della MSE continua?

Run: python experiments/step7_vq_latent.py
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
from tiny_reasoner.model.latent import VQAutoencoder

dev = "mps" if torch.backends.mps.is_available() else "cpu"
tok = CharTokenizer()
cfg = GenConfig(min_depth=2, max_depth=2, ops=("+", "-"))
M, K = 8, 64


def valid_next(node):
    out = set()
    for s in reducible_sites(node):
        op, a, b = get_at(node, s)
        out.add(render(set_at(node, s, OPS[op](a, b))))
    return out


def collect_states(n, seed):
    rng = random.Random(seed); st = set()
    for _ in range(n):
        node = gen_expr(rng, cfg); tr = random_trace(node, rng)
        st.add(render(node))
        for s in tr.steps:
            st.add(render(s.from_state)); st.add(render(s.to_state))
    return list(st)


def ae_batch(states, pad):
    enc = [tok.encode(s) for s in states]
    di = [[tok.bos_id] + e for e in enc]; lb = [e + [tok.eos_id] for e in enc]
    L = max(len(e) for e in enc); Ld = L + 1
    P = lambda q, n, f: [x + [f] * (n - len(x)) for x in q]
    ea = [[True] * len(e) + [False] * (L - len(e)) for e in enc]
    da = [[True] * (len(e) + 1) + [False] * (Ld - len(e) - 1) for e in enc]
    return (torch.tensor(P(enc, L, pad)), torch.tensor(ea),
            torch.tensor(P(di, Ld, pad)), torch.tensor(da), torch.tensor(P(lb, Ld, pad)))


def train_ae(max_len, epochs=25):
    states = collect_states(3000, 0)
    ae = VQAutoencoder(tok.vocab_size, max_len, tok.pad_id, tok.bos_id, tok.eos_id,
                       d_model=128, d_latent=64, n_layers=3, n_heads=4, M=M, K=K).to(dev)
    opt = torch.optim.AdamW(ae.parameters(), lr=3e-4)
    lf = nn.CrossEntropyLoss(ignore_index=tok.pad_id)
    for ep in range(epochs):
        ae.train(); random.Random(ep).shuffle(states)
        for i in range(0, len(states), 64):
            enc, ea, di, da, lb = [x.to(dev) for x in ae_batch(states[i:i + 64], tok.pad_id)]
            logits, vq = ae(enc, ea, di, da)
            loss = lf(logits.reshape(-1, tok.vocab_size), lb.reshape(-1)) + vq
            opt.zero_grad(); loss.backward(); opt.step()
    ae.eval()
    return ae


def encode_codes(ae, strings, bs=128):
    cs = []
    for i in range(0, len(strings), bs):
        b = strings[i:i + bs]; enc = [tok.encode(s) for s in b]; L = max(len(e) for e in enc)
        encT = torch.tensor([e + [tok.pad_id] * (L - len(e)) for e in enc]).to(dev)
        ea = torch.tensor([[True] * len(e) + [False] * (L - len(e)) for e in enc]).to(dev)
        cs.append(ae.encode_codes(encT, ea))
    return torch.cat(cs)


class CodeTransition(nn.Module):
    """AR sui M codici: predice i codici del prossimo stato dato i codici dello stato."""
    def __init__(self, M, K, d=128, n_layers=3, n_heads=4):
        super().__init__()
        self.M, self.K, self.bos = M, K, K
        self.in_emb = nn.Embedding(K, d)
        self.out_emb = nn.Embedding(K + 1, d)     # +1 = BOS
        self.slot = nn.Embedding(2 * M, d)
        layer = nn.TransformerEncoderLayer(d, n_heads, 4 * d, 0.1, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.tr = nn.TransformerEncoder(layer, n_layers)
        self.head = nn.Linear(d, K)

    def _h(self, in_codes, out_in):
        B = in_codes.size(0); dev = in_codes.device
        ip = torch.arange(self.M, device=dev); op = torch.arange(self.M, device=dev) + self.M
        x = torch.cat([self.in_emb(in_codes) + self.slot(ip)[None],
                       self.out_emb(out_in) + self.slot(op)[None]], dim=1)   # (B,2M,d)
        S = 2 * self.M
        causal = torch.triu(torch.full((S, S), float("-inf"), device=dev), diagonal=1)
        return self.tr(x, mask=causal)

    def forward(self, in_codes, out_codes):
        B = in_codes.size(0)
        bos = torch.full((B, 1), self.bos, dtype=torch.long, device=in_codes.device)
        out_in = torch.cat([bos, out_codes[:, :-1]], dim=1)
        return self.head(self._h(in_codes, out_in)[:, self.M:, :])           # (B,M,K)

    @torch.no_grad()
    def sample(self, in_codes, temperature=1.0):
        B = in_codes.size(0); dev = in_codes.device
        cur = torch.zeros(B, self.M, dtype=torch.long, device=dev)
        out_in = torch.full((B, self.M), self.bos, dtype=torch.long, device=dev)
        for j in range(self.M):
            logits = self.head(self._h(in_codes, out_in)[:, self.M + j, :])  # (B,K)
            if temperature > 0:
                nxt = torch.multinomial(torch.softmax(logits / temperature, -1), 1).squeeze(-1)
            else:
                nxt = logits.argmax(-1)
            cur[:, j] = nxt
            if j + 1 < self.M:
                out_in[:, j + 1] = nxt
        return cur


def main():
    t0 = time.time()
    max_len = max(len(tok.encode(s)) for s in collect_states(3000, 0)) + 2
    print(f"max_len {max_len} | M={M} K={K} | addestro VQ-autoencoder...", flush=True)
    ae = train_ae(max_len)
    # recon-val rapido
    val_states = collect_states(400, 999)[:300]
    cc = encode_codes(ae, val_states)
    gen = []
    for i in range(0, len(cc), 128):
        gen += [tok.decode(g) for g in ae.generate_codes(cc[i:i + 128], max_len=max_len, device=dev)]
    recon = 100 * sum(g == s for g, s in zip(gen, val_states)) / len(val_states)
    print(f"recon-val VQ {recon:.0f}% | addestro transizione sui codici...", flush=True)

    rng = random.Random(0); froms, tos = [], []
    for _ in range(3000):
        node = gen_expr(rng, cfg); tr = random_trace(node, rng)
        for st in tr.steps:
            froms.append(render(st.from_state)); tos.append(render(st.to_state))
    cf = encode_codes(ae, froms); ct = encode_codes(ae, tos)
    trm = CodeTransition(M, K).to(dev)
    opt = torch.optim.AdamW(trm.parameters(), lr=1e-3); ce = nn.CrossEntropyLoss()
    for ep in range(60):
        perm = torch.randperm(len(cf))
        for i in range(0, len(cf), 256):
            idx = perm[i:i + 256]
            loss = ce(trm(cf[idx], ct[idx]).reshape(-1, K), ct[idx].reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
    trm.eval()

    vrng = random.Random(777); val_nodes = []
    while len(val_nodes) < 600:
        n = gen_expr(vrng, cfg); trc = random_trace(n, vrng)
        for st in trc.steps:
            val_nodes.append(st.from_state)
    cin = encode_codes(ae, [render(n) for n in val_nodes])
    out_codes = trm.sample(cin, temperature=1.0)
    decoded = []
    for i in range(0, len(out_codes), 128):
        decoded += [tok.decode(g) for g in ae.generate_codes(out_codes[i:i + 128], max_len=max_len, device=dev)]
    bs = defaultdict(lambda: [0, 0]); ex2 = None
    for n, dec in zip(val_nodes, decoded):
        ns = len(reducible_sites(n)); bs[ns][1] += 1
        if dec in valid_next(n):
            bs[ns][0] += 1
        elif ns == 2 and ex2 is None:
            ex2 = (render(n), sorted(valid_next(n)), dec)
    print(f"\nVQ-LATENTE — validita prossimo-stato ({time.time()-t0:.0f}s):")
    for ns in sorted(bs):
        print(f"  {ns} siti (n={bs[ns][1]}): {100 * bs[ns][0] / max(bs[ns][1], 1):.0f}% valido")
    if ex2:
        print(f"esempio 2-siti: stato {ex2[0]} | validi {ex2[1]} | decodificato {ex2[2]!r}")


if __name__ == "__main__":
    main()
