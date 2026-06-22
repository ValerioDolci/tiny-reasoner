"""STEP 2c — increment 1: ritenzione pura (associative recall con sovrascritture).
Stesso modello, CORE SCAMBIABILE (ablation Opus): attn=APPEND (contesto pieno O(L²)) vs
ssm=FOLD (stato bounded O(L)). Testa di CLASSIFICAZIONE (stato finale → 97 classi) → isola
la ritenzione dal confound-copia. Crossover: accuracy vs lunghezza stream.

Token: 1 token per VALORE (no cifre → niente copia). Stream di scritture rd<-v + query rm.
Env QUICK=1 → smoke corto.  venv/bin/python3 /tmp/srm_exp1.py
"""
import os, sys, time, random
import os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import torch, torch.nn as nn
from tiny_reasoner.model.ssm import SSMLayer

dev = "mps" if torch.backends.mps.is_available() else "cpu"
P = 97; R = 8
PAD, QUERY = 0, 1
REG0 = 2; VAL0 = REG0 + R; VOCAB = VAL0 + P
QUICK = os.environ.get("QUICK") == "1"


def gen(rng, n_writes):
    last = {}; toks = []
    for _ in range(n_writes):
        d = rng.randrange(R); v = rng.randrange(P)
        last[d] = v; toks += [REG0 + d, VAL0 + v]
    m = rng.choice(list(last))
    toks += [QUERY, REG0 + m]
    return toks, last[m]


def make(rng, n, n_writes):
    return [gen(rng, n_writes) for _ in range(n)]


def collate(batch):
    L = max(len(t) for t, _ in batch)
    x = torch.full((len(batch), L), PAD, dtype=torch.long)
    m = torch.zeros((len(batch), L), dtype=torch.bool)
    y = torch.zeros(len(batch), dtype=torch.long)
    for i, (t, a) in enumerate(batch):
        x[i, :len(t)] = torch.tensor(t); m[i, :len(t)] = True; y[i] = a
    return x, m, y


class Net(nn.Module):
    def __init__(self, core, d=128, nl=4):
        super().__init__()
        self.core = core
        self.emb = nn.Embedding(VOCAB, d)
        self.pos = nn.Embedding(4096, d)
        if core == "attn":
            layer = nn.TransformerEncoderLayer(d, 4, 4 * d, 0.1, activation="gelu",
                                               batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, nl)
        else:
            self.layers = nn.ModuleList([SSMLayer(d) for _ in range(nl)])
        self.head = nn.Linear(d, P)

    def forward(self, x, mask):
        T = x.size(1); pos = torch.arange(T, device=x.device)
        h = self.emb(x) + self.pos(pos)[None]
        if self.core == "attn":
            causal = torch.triu(torch.full((T, T), float("-inf"), device=x.device), 1)
            h = self.enc(h, mask=causal, src_key_padding_mask=~mask)
        else:
            for l in self.layers:
                h = l(h, mask)
        idx = mask.sum(1) - 1
        last = h[torch.arange(h.size(0)), idx]
        return self.head(last)


def batched(x, b):
    for i in range(0, len(x), b):
        yield x[i:i + b]


def run(core, n_writes, n_train, n_val, epochs):
    rng = random.Random(0); tr = make(rng, n_train, n_writes)
    vr = random.Random(1); va = make(vr, n_val, n_writes)
    m = Net(core).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4); lf = nn.CrossEntropyLoss()
    for ep in range(epochs):
        m.train(); random.Random(ep).shuffle(tr)
        for b in batched(tr, 64):
            x, mk, y = [t.to(dev) for t in collate(b)]
            loss = lf(m(x, mk), y); opt.zero_grad(); loss.backward(); opt.step()
    m.eval(); ok = 0
    with torch.no_grad():
        for b in batched(va, 256):
            x, mk, y = [t.to(dev) for t in collate(b)]
            ok += (m(x, mk).argmax(-1) == y).sum().item()
    return 100 * ok / len(va)


def main():
    print(f"device={dev} QUICK={QUICK} | vocab {VOCAB} | chance {100/P:.1f}%", flush=True)
    if QUICK:
        lengths = [8, 24]; ntr, nval, ep = 4000, 800, 12
    else:
        lengths = [8, 16, 32, 64]; ntr, nval, ep = 10000, 1500, 30
    print(f"{'n_writes':9s} {'APPEND(attn)':14s} {'FOLD(ssm)':12s}", flush=True)
    for L in lengths:
        t0 = time.time()
        a = run("attn", L, ntr, nval, ep)
        s = run("ssm", L, ntr, nval, ep)
        print(f"{L:<9d} {a:6.1f}%        {s:6.1f}%     ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
