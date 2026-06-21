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


class LatentDiffusion(nn.Module):
    """DDPM NEL LATENTE: denoiser condizionato su z(stato) per CAMPIONARE z(stato_dopo).
    Campiona UNA moda da p(z'|z) invece di mediarne due (MSE) → dovrebbe gestire la
    multimodalità senza il garbling della sintassi discreta.
    """
    def __init__(self, d_latent, T=100, hidden=256, t_dim=64):
        super().__init__()
        self.T = T
        betas = torch.linspace(1e-4, 0.02, T)
        self.register_buffer("betas", betas)
        self.register_buffer("abar", torch.cumprod(1.0 - betas, 0))
        self.t_emb = nn.Embedding(T, t_dim)
        self.net = nn.Sequential(
            nn.Linear(2 * d_latent + t_dim, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, d_latent))

    def _eps(self, zt, t, cond):
        return self.net(torch.cat([zt, cond, self.t_emb(t)], dim=-1))

    def loss(self, z0, cond):
        B = z0.size(0)
        t = torch.randint(0, self.T, (B,), device=z0.device)
        ab = self.abar[t].unsqueeze(-1)
        eps = torch.randn_like(z0)
        zt = ab.sqrt() * z0 + (1 - ab).sqrt() * eps
        return ((self._eps(zt, t, cond) - eps) ** 2).mean()

    @torch.no_grad()
    def sample(self, cond):
        B, d = cond.shape
        z = torch.randn(B, d, device=cond.device)
        for ti in reversed(range(self.T)):
            t = torch.full((B,), ti, device=cond.device, dtype=torch.long)
            ab = self.abar[t].unsqueeze(-1)
            beta = self.betas[t].unsqueeze(-1)
            eps = self._eps(z, t, cond)
            mean = (z - beta / (1 - ab).sqrt() * eps) / (1.0 - beta).sqrt()
            z = mean if ti == 0 else mean + beta.sqrt() * torch.randn_like(z)
        return z


class ProductVQ(nn.Module):
    """Product quantization di z: divide z in M parti, quantizza ognuna su un codebook
    da K voci → ogni stato diventa M codici DISCRETI. Atteso: i codici 'snappano' a stati
    validi (robusto) e la transizione può predirli in modo categorico (no regression-to-mean).
    """
    def __init__(self, d, M=8, K=64, beta=0.25):
        super().__init__()
        assert d % M == 0
        self.M, self.K, self.dc, self.beta = M, K, d // M, beta
        self.codebooks = nn.Parameter(torch.randn(M, K, self.dc) * 0.1)

    def quantize(self, z):
        B = z.size(0)
        zc = z.view(B, self.M, self.dc)                                  # (B,M,dc)
        d2 = ((zc.unsqueeze(2) - self.codebooks.unsqueeze(0)) ** 2).sum(-1)  # (B,M,K)
        codes = d2.argmin(-1)                                            # (B,M)
        zq = self.lookup(codes)
        vq = ((zq.detach() - z) ** 2).mean() * self.beta + ((zq - z.detach()) ** 2).mean()
        zq_st = z + (zq - z).detach()                                    # straight-through
        return zq_st, codes, vq

    def lookup(self, codes):
        B = codes.size(0)
        parts = torch.stack([self.codebooks[m][codes[:, m]] for m in range(self.M)], dim=1)
        return parts.reshape(B, self.M * self.dc)


class VQAutoencoder(LatentAutoencoder):
    """Autoencoder con collo di bottiglia DISCRETO (product-VQ) su z."""
    def __init__(self, *args, M=8, K=64, **kw):
        super().__init__(*args, **kw)
        self.pq = ProductVQ(self.to_latent.out_features, M, K)

    def forward(self, tokens, attn, dec_in, dec_attn):
        zq, _, vq = self.pq.quantize(self.encode(tokens, attn))
        return self._decode(zq, dec_in, ~dec_attn), vq

    def encode_codes(self, tokens, attn):
        with torch.no_grad():
            _, codes, _ = self.pq.quantize(self.encode(tokens, attn))
        return codes

    @torch.no_grad()
    def generate_codes(self, codes, max_len=None, device="cpu"):
        return self.generate(self.pq.lookup(codes), max_len=max_len, device=device)
