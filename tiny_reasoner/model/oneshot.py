"""Realizzatore one-shot masked-parallel: predice TUTTO il chunk in un colpo.

Baseline "che deve rompersi" sulla multimodalità: predicendo le posizioni in modo
~indipendente, mescola le mode -> passi "frankenstein" invalidi (vedi NOTES, #5).
Transformer encoder bidirezionale; al blocco di ``<mask>`` produce la distribuzione
sui token del chunk.
"""
import torch
import torch.nn as nn

from .base import ChunkRealizer


class OneShotRealizer(ChunkRealizer):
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

    def forward(self, input_ids, attn_mask):
        B, S = input_ids.shape
        pos = torch.arange(S, device=input_ids.device)
        x = self.tok_emb(input_ids) + self.pos_emb(pos)[None, :, :]
        # src_key_padding_mask: True = IGNORA -> passiamo ~attn_mask
        x = self.encoder(x, src_key_padding_mask=~attn_mask)
        logits = self.head(x)
        return logits[:, self.max_ctx:self.max_ctx + self.chunk_len, :]

    @torch.no_grad()
    def realize(self, contexts, device, temperature=0.0):
        """contexts: lista di liste di token-id. Ritorna i token del chunk (B x chunk_len).
        temperature=0 → argmax (greedy); >0 → campionamento."""
        B = len(contexts)
        inp = torch.full((B, self.seq_len), self.pad_id, dtype=torch.long)
        attn = torch.zeros((B, self.seq_len), dtype=torch.bool)
        for i, c in enumerate(contexts):
            c = c[-self.max_ctx:]
            if c:
                inp[i, :len(c)] = torch.tensor(c, dtype=torch.long)
                attn[i, :len(c)] = True
            inp[i, self.max_ctx:] = self.mask_id
            attn[i, self.max_ctx:] = True
        logits = self.forward(inp.to(device), attn.to(device))   # (B, L, V)
        if temperature > 0:
            Bn, Ln, Vn = logits.shape
            probs = torch.softmax(logits / temperature, dim=-1).reshape(-1, Vn)
            return torch.multinomial(probs, 1).reshape(Bn, Ln).cpu().tolist()
        return logits.argmax(-1).cpu().tolist()
