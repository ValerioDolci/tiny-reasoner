"""STEP 2c — confronto a 3 vie sul task di ritenzione.
Core scambiabili (ablation):
  attn = APPEND : self-attn causale su TUTTO il contesto (O(L²), accesso pieno)
  ssm  = FOLD ingenuo : stato ricorrente diagonale bounded (O(L))
  slot = FOLD bounded FATTO BENE : K slot latenti + cross-attn sui chunk dello stream,
         ricorrente weight-tied (O(L·K), stato bounded MA con accesso posizionale)
Testa di classificazione (→97 classi). Riusa gen/collate da srm_exp1.

Env: QUICK=1 smoke; LENGTHS="8,16,32" override; EP, NTR override.
"""
import os, sys, time, random
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)                                                  # per importare srm_exp1 (sibling)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(_HERE))))  # project root
import torch, torch.nn as nn
from srm_exp1 import gen, collate, batched, P, VOCAB, PAD
from tiny_reasoner.model.ssm import SSMLayer

dev = "mps" if torch.backends.mps.is_available() else "cpu"
QUICK = os.environ.get("QUICK") == "1"


class SlotCore(nn.Module):
    """K slot latenti bounded; cross-attn sui chunk dello stream, ricorrente weight-tied."""
    def __init__(self, d, K=16, chunk=8, heads=4):
        super().__init__()
        self.K, self.chunk = K, chunk
        self.slots0 = nn.Parameter(torch.randn(K, d) * 0.02)
        self.n1 = nn.LayerNorm(d); self.cross = nn.MultiheadAttention(d, heads, batch_first=True)
        self.n2 = nn.LayerNorm(d); self.sa = nn.MultiheadAttention(d, heads, batch_first=True)
        self.n3 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, h, mask):                       # h (B,T,d), mask (B,T) bool
        B, T, d = h.shape
        slots = self.slots0[None].expand(B, -1, -1).contiguous()
        for s in range(0, T, self.chunk):
            ck = h[:, s:s + self.chunk]; cm = mask[:, s:s + self.chunk]
            real = cm.any(1)                          # (B,) sample ha token reali nel chunk?
            kp = (~cm).clone(); kp[~real, 0] = False  # evita righe tutte-mascherate (NaN)
            a, _ = self.cross(self.n1(slots), ck, ck, key_padding_mask=kp, need_weights=False)
            new = slots + a
            sout, _ = self.sa(self.n2(new), self.n2(new), self.n2(new), need_weights=False)
            new = new + sout
            new = new + self.ff(self.n3(new))
            slots = torch.where(real[:, None, None], new, slots)   # congela i sample finiti
        return slots                                  # (B,K,d)


class Net(nn.Module):
    def __init__(self, core, d=128, nl=4):
        super().__init__()
        self.core = core
        self.emb = nn.Embedding(VOCAB, d); self.pos = nn.Embedding(4096, d)
        if core == "attn":
            layer = nn.TransformerEncoderLayer(d, 4, 4 * d, 0.1, activation="gelu",
                                               batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, nl)
        elif core == "ssm":
            self.layers = nn.ModuleList([SSMLayer(d) for _ in range(nl)])
        else:
            self.slot = SlotCore(d, K=16, chunk=8)
            self.readout = nn.MultiheadAttention(d, 4, batch_first=True)  # query-conditioned
        self.head = nn.Linear(d, P)

    def forward(self, x, mask):
        T = x.size(1); pos = torch.arange(T, device=x.device)
        h = self.emb(x) + self.pos(pos)[None]
        if self.core == "attn":
            causal = torch.triu(torch.full((T, T), float("-inf"), device=x.device), 1)
            h = self.enc(h, mask=causal, src_key_padding_mask=~mask)
            idx = mask.sum(1) - 1; return self.head(h[torch.arange(h.size(0)), idx])
        if self.core == "ssm":
            for l in self.layers:
                h = l(h, mask)
            idx = mask.sum(1) - 1; return self.head(h[torch.arange(h.size(0)), idx])
        slots = self.slot(h, mask)                     # (B,K,d)
        idx = mask.sum(1) - 1                            # posizione del token-query (reg interrogato)
        q = h[torch.arange(h.size(0)), idx].unsqueeze(1)   # (B,1,d)
        r, _ = self.readout(q, slots, slots, need_weights=False)  # cross-attn query→slot
        return self.head(r.squeeze(1))


def run(core, n_writes, ntr, nval, epochs):
    rng = random.Random(0); tr = [gen(rng, n_writes) for _ in range(ntr)]
    vr = random.Random(1); va = [gen(vr, n_writes) for _ in range(nval)]
    m = Net(core).to(dev)
    npar = sum(p.numel() for p in m.parameters()) / 1e6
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
    return 100 * ok / len(va), npar


def main():
    print(f"device={dev} QUICK={QUICK} | chance {100/P:.1f}%", flush=True)
    if QUICK:
        lengths = [8, 32]; ntr, nval, ep = 4000, 800, 12
    else:
        lengths = [int(x) for x in os.environ.get("LENGTHS", "8,16,32,64").split(",")]
        ntr = int(os.environ.get("NTR", 16000)); nval = 1500; ep = int(os.environ.get("EP", 40))
    print(f"lengths {lengths} | ntr {ntr} ep {ep}", flush=True)
    print(f"{'L':5s} {'APPEND(attn)':14s} {'FOLD(ssm)':12s} {'FOLD(slot+attn)':16s}", flush=True)
    for L in lengths:
        t0 = time.time()
        a, pa = run("attn", L, ntr, nval, ep)
        s, ps = run("ssm", L, ntr, nval, ep)
        sl, psl = run("slot", L, ntr, nval, ep)
        print(f"{L:<5d} {a:6.1f}%        {s:6.1f}%      {sl:6.1f}%   "
              f"(attn {pa:.2f}M ssm {ps:.2f}M slot {psl:.2f}M) [{time.time()-t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
