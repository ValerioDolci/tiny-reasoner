"""SSM minimale (attention-free, stato fisso) — backbone alla Mamba/RWKV, puro PyTorch.

Ricorrenza lineare DIAGONALE gated con decadimento input-dipendente (selettività):
    h_t = dt_t ⊙ h_{t-1} + (1 - dt_t) ⊙ v_t
Stato di dimensione FISSA, tempo lineare in T, niente attenzione (niente O(n²)).
Causale per costruzione. I token di pad sono "trasparenti" (dt=1 → h invariato).

NB: la Mamba ufficiale usa kernel CUDA; qui versione di riferimento per MPS/CPU (loop su
T, ok per sequenze corte). Serve come BASE testata; l'efficienza vera è su contesti lunghi.
"""
import torch
import torch.nn as nn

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
        B, T, _ = x.shape
        res = x
        xn = self.norm(x)
        v, z = self.in_proj(xn).chunk(2, dim=-1)     # (B,T,di)
        dt = torch.sigmoid(self.dt_proj(xn))         # (B,T,di) in (0,1)
        m = attn_mask.unsqueeze(-1).to(v.dtype)      # 1 reale, 0 pad
        dt = dt * m + (1.0 - m)                       # pad → dt=1 (stato invariato)
        h = torch.zeros(B, v.size(-1), device=x.device, dtype=v.dtype)
        outs = []
        for t in range(T):
            h = dt[:, t] * h + (1 - dt[:, t]) * v[:, t]
            outs.append(h)
        y = torch.stack(outs, dim=1) * torch.sigmoid(z)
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
