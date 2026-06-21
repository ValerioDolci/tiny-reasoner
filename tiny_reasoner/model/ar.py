"""Realizzatore AUTOREGRESSIVO (causale) — baseline di controllo.

Genera il chunk token-per-token: committa UNA scelta alla volta condizionando sui
token precedenti, quindi non può "mescolare" due opzioni valide come il parallelo.
Atteso: ~tetto sia sul deterministico sia sul multimodale. Stesso backbone, ma
attenzione CAUSALE e input = [context ; target] (teacher forcing in training).
Convenzione posizioni come i paralleli: i logit a posizione (max_ctx-1+j) predicono
il token-chunk j.
"""
import torch
import torch.nn as nn

from .base import ChunkRealizer


class ARRealizer(ChunkRealizer):
    def __init__(self, vocab_size, max_ctx, chunk_len, pad_id, mask_id,
                 d_model=128, n_layers=4, n_heads=4, dropout=0.1):
        super().__init__()
        self.max_ctx = max_ctx
        self.chunk_len = chunk_len
        self.pad_id = pad_id
        self.mask_id = mask_id
        self.seq_len = max_ctx + chunk_len
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(self.seq_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, dim_feedforward=4 * d_model, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers)
        self.head = nn.Linear(d_model, vocab_size)

    def _run(self, input_ids, attn_mask):
        B, S = input_ids.shape
        pos = torch.arange(S, device=input_ids.device)
        x = self.tok_emb(input_ids) + self.pos_emb(pos)[None, :, :]
        causal = torch.triu(torch.full((S, S), float("-inf"), device=input_ids.device), diagonal=1)
        x = self.encoder(x, mask=causal, src_key_padding_mask=~attn_mask)
        return self.head(x)

    def forward(self, input_ids, attn_mask):
        logits = self._run(input_ids, attn_mask)
        return logits[:, self.max_ctx - 1: self.max_ctx - 1 + self.chunk_len, :]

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
            logits = self.forward(inp.to(device), attn.to(device))[:, j, :]   # (B, V)
            if temperature > 0:
                probs = torch.softmax(logits / temperature, dim=-1)
                nxt = torch.multinomial(probs, 1).squeeze(-1).cpu().tolist()
            else:
                nxt = logits.argmax(-1).cpu().tolist()
            for i in range(B):
                gen[i].append(nxt[i])
        return gen
