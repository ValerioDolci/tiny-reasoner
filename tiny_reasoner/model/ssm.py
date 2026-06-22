"""SSM minimale (attention-free, stato fisso) — backbone alla Mamba/RWKV, puro PyTorch.

Ricorrenza lineare DIAGONALE gated con decadimento input-dipendente (selettività):
    h_t = dt_t ⊙ h_{t-1} + (1 - dt_t) ⊙ v_t
Stato di dimensione FISSA, tempo lineare in T, niente attenzione (niente O(n²)).
Causale per costruzione. I token di pad sono "trasparenti" (dt=1 → h invariato).

NB: la Mamba ufficiale usa kernel CUDA; qui versione di riferimento puro PyTorch per
MPS/CPU. La ricorrenza è risolta con uno SCAN PARALLELO (Hillis-Steele, ~log2(T) passi
vettorizzati invece di T): output identico al loop sequenziale (errore ~1e-7) ma grafo
autograd profondo log2(T) → backward ~3.7x più veloce su MPS (loop 520ms → 139ms/step).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import ChunkRealizer


class SSMLayer(nn.Module):
    def __init__(self, d, expand=2):
        super().__init__()
        di = d * expand
        self.norm = nn.LayerNorm(d)
        self.in_proj = nn.Linear(d, 2 * di)
        self.dt_proj = nn.Linear(d, di)
        self.out_proj = nn.Linear(di, d)

    def forward(self, x, attn_mask):                 # x (B,T,d), attn_mask (B,T) bool
        T = x.size(1)
        res = x
        xn = self.norm(x)
        v, z = self.in_proj(xn).chunk(2, dim=-1)     # (B,T,di)
        dt = torch.sigmoid(self.dt_proj(xn))         # (B,T,di) in (0,1)
        m = attn_mask.unsqueeze(-1).to(v.dtype)      # 1 reale, 0 pad
        dt = dt * m + (1.0 - m)                       # pad → dt=1 (stato invariato)
        # h_t = dt_t·h_{t-1} + (1-dt_t)·v_t  via scan parallelo di Hillis-Steele:
        # inclusive scan della ricorrenza lineare (a=dt, b=(1-dt)·v), causale, ~log2(T) passi.
        A = dt
        h = (1.0 - dt) * v
        d = 1
        while d < T:
            A_prev = F.pad(A[:, :T - d], (0, 0, d, 0), value=1.0)   # shift dx d, pad identità (×1)
            h_prev = F.pad(h[:, :T - d], (0, 0, d, 0), value=0.0)   # shift dx d, pad 0 (+0)
            h = A * h_prev + h
            A = A * A_prev
            d *= 2
        y = h * torch.sigmoid(z)
        return res + self.out_proj(y)


class SSMRealizer(ChunkRealizer):
    """Realizzatore attention-free (stack di SSMLayer), generazione AR. Stessa convenzione
    di posizioni dell'ARRealizer: i logit a (max_ctx-1+j) predicono il token-chunk j."""
    def __init__(self, vocab_size, max_ctx, chunk_len, pad_id, mask_id,
                 d_model=128, n_layers=4, n_heads=4, dropout=0.1, R=1):
        super().__init__()
        self.R = R
        self.max_ctx, self.chunk_len = max_ctx, chunk_len
        self.pad_id, self.mask_id = pad_id, mask_id
        self.seq_len = max_ctx + chunk_len
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(self.seq_len, d_model)
        self.layers = nn.ModuleList([SSMLayer(d_model) for _ in range(n_layers)])
        self.head = nn.Linear(d_model, vocab_size)

    def _run(self, input_ids, attn_mask):
        S = input_ids.size(1)
        pos = torch.arange(S, device=input_ids.device)
        x = self.tok_emb(input_ids) + self.pos_emb(pos)[None, :, :]
        for _ in range(self.R):                       # recurrent-depth: stack iterato R volte
            for layer in self.layers:
                x = layer(x, attn_mask)
        return self.head(x)

    def forward(self, input_ids, attn_mask):
        return self._run(input_ids, attn_mask)[:, self.max_ctx - 1:self.max_ctx - 1 + self.chunk_len, :]

    @torch.no_grad()
    def realize(self, contexts, device, temperature=0.0):
        B = len(contexts)
        ctx = [c[-self.max_ctx:] for c in contexts]
        gen = [[] for _ in range(B)]
        for j in range(self.chunk_len):
            inp = torch.full((B, self.seq_len), self.pad_id, dtype=torch.long)
            attn = torch.zeros((B, self.seq_len), dtype=torch.bool)
            for i in range(B):
                c = ctx[i]
                if c:
                    inp[i, :len(c)] = torch.tensor(c, dtype=torch.long)
                    attn[i, :len(c)] = True
                for k in range(j):
                    inp[i, self.max_ctx + k] = gen[i][k]
                    attn[i, self.max_ctx + k] = True
            logits = self.forward(inp.to(device), attn.to(device))[:, j, :]
            if temperature > 0:
                nxt = torch.multinomial(torch.softmax(logits / temperature, -1), 1).squeeze(-1).cpu().tolist()
            else:
                nxt = logits.argmax(-1).cpu().tolist()
            for i in range(B):
                gen[i].append(nxt[i])
        return gen
