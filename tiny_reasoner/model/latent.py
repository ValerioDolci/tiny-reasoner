"""Autoencoder latente: stato (sequenza di token) <-> vettore latente z.

Mattone per la "via latente": encode(stato) -> z (continuo, decodificabile per AUDIT),
decoder autoregressivo z -> stato. Serve a testare se ragionare nel latente
(transizione z_stato -> z_next) gestisce la multimodalità o cade nella regression-to-mean.
"""
import torch
import torch.nn as nn


class LatentAutoencoder(nn.Module):
    def __init__(self, vocab, max_len, pad_id, bos_id, eos_id,
                 d_model=128, d_latent=64, n_layers=3, n_heads=4, dropout=0.1):
        super().__init__()
        self.pad_id, self.bos_id, self.eos_id = pad_id, bos_id, eos_id
        self.max_len = max_len
        self.tok_emb = nn.Embedding(vocab, d_model)
        self.enc_pos = nn.Embedding(max_len, d_model)
        self.dec_pos = nn.Embedding(max_len + 2, d_model)
        el = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout,
                                        activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(el, n_layers)
        self.to_latent = nn.Linear(d_model, d_latent)
        self.from_latent = nn.Linear(d_latent, d_model)
        dl = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout,
                                        activation="gelu", batch_first=True, norm_first=True)
        self.decoder = nn.TransformerEncoder(dl, n_layers)
        self.head = nn.Linear(d_model, vocab)

    def encode(self, tokens, attn):
        """tokens (B,S), attn (B,S) bool → z (B, d_latent) via mean-pool sui non-pad."""
        S = tokens.size(1)
        pos = torch.arange(S, device=tokens.device)
        h = self.encoder(self.tok_emb(tokens) + self.enc_pos(pos)[None], src_key_padding_mask=~attn)
        m = attn.unsqueeze(-1).float()
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1)
        return self.to_latent(pooled)

    def _decode(self, z, dec_in, dec_kpm):
        T = dec_in.size(1)
        pos = torch.arange(T, device=z.device)
        x = self.tok_emb(dec_in) + self.dec_pos(pos)[None] + self.from_latent(z).unsqueeze(1)
        causal = torch.triu(torch.full((T, T), float("-inf"), device=z.device), diagonal=1)
        h = self.decoder(x, mask=causal, src_key_padding_mask=dec_kpm)
        return self.head(h)

    def forward(self, tokens, attn, dec_in, dec_attn):
        z = self.encode(tokens, attn)
        return self._decode(z, dec_in, ~dec_attn)

    @torch.no_grad()
    def generate(self, z, max_len=None, device="cpu"):
        """Generazione AR a LUNGHEZZA FISSA (identica al teacher-forcing): sequenza
        [BOS, ...] paddata, riempita incrementalmente. Ritorna lista di liste di
        token-id (senza BOS, troncate all'EOS)."""
        max_len = max_len or self.max_len
        B = z.size(0)
        T = max_len + 1
        seq = torch.full((B, T), self.pad_id, dtype=torch.long, device=device)
        seq[:, 0] = self.bos_id
        attn = torch.zeros((B, T), dtype=torch.bool, device=device)
        attn[:, 0] = True
        out = [[] for _ in range(B)]
        done = [False] * B
        for j in range(max_len):
            nxt = self._decode(z, seq, ~attn)[:, j, :].argmax(-1).tolist()
            for i in range(B):
                if done[i]:
                    continue
                if nxt[i] == self.eos_id:
                    done[i] = True
                else:
                    out[i].append(nxt[i])
                    seq[i, j + 1] = nxt[i]
                    attn[i, j + 1] = True
            if all(done):
                break
        return out
