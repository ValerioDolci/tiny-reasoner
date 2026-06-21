"""Core RICORSIVO (recurrent-depth, stile Huginn/Ouro) — idea originale di Valerio.

Un blocco condiviso (n_layers) iterato R volte (WEIGHT-TIED) invece di N layer
indipendenti → profondità effettiva = n_layers × R con i parametri di n_layers.
R è regolabile A TEST-TIME (più iterazioni = più compute per "pensare di più").
AR-style (causale) come l'ARRealizer, di cui riusa forward/realize.
"""
import torch

from .ar import ARRealizer


class RecurrentRealizer(ARRealizer):
    def __init__(self, vocab_size, max_ctx, chunk_len, pad_id, mask_id,
                 d_model=128, n_layers=2, n_heads=4, dropout=0.1, R=4):
        super().__init__(vocab_size, max_ctx, chunk_len, pad_id, mask_id,
                         d_model=d_model, n_layers=n_layers, n_heads=n_heads, dropout=dropout)
        self.R = R

    def _run(self, input_ids, attn_mask):
        B, S = input_ids.shape
        pos = torch.arange(S, device=input_ids.device)
        x = self.tok_emb(input_ids) + self.pos_emb(pos)[None, :, :]
        causal = torch.triu(torch.full((S, S), float("-inf"), device=input_ids.device), diagonal=1)
        for _ in range(self.R):                       # blocco condiviso iterato R volte
            x = self.encoder(x, mask=causal, src_key_padding_mask=~attn_mask)
        return self.head(x)
