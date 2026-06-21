"""Realizzatore a discrete-diffusion (absorbing/masked state).

Riusa l'identica architettura del one-shot (Transformer encoder); cambiano:
- **Training**: si maschera solo una FRAZIONE dei token del chunk (non tutti) e si
  predicono i mascherati vedendo i rivelati → il modello impara a COORDINARE
  (collate_diffusion in encoding.py). Il blocco è SEMPRE interamente atteso (coerente
  con l'inferenza). Il one-shot è il caso limite "100% mascherato".
- **Generazione**: unmasking ITERATIVO stile MaskGIT — a ogni passo si predicono
  TUTTE le posizioni, si tengono le più sicure e si **ri-mascherano** le meno sicure
  (cosine schedule). Il ri-mascheramento permette di CORREGGERE gli errori iniziali
  (il sampler precedente committava e non tornava mai indietro → garbage propagato).
"""
import math

import torch

from .oneshot import OneShotRealizer


class DiffusionRealizer(OneShotRealizer):
    """Stesso forward del one-shot; `realize` fa unmasking iterativo con remasking."""

    @torch.no_grad()
    def realize(self, contexts, device, steps=8, temperature=0.0):
        B = len(contexts)
        L = self.chunk_len
        base = torch.full((B, self.seq_len), self.pad_id, dtype=torch.long)
        attn = torch.zeros((B, self.seq_len), dtype=torch.bool)
        for i, c in enumerate(contexts):
            c = c[-self.max_ctx:]
            if c:
                base[i, :len(c)] = torch.tensor(c, dtype=torch.long)
                attn[i, :len(c)] = True
            attn[i, self.max_ctx:] = True
        base = base.to(device)
        attn = attn.to(device)

        block = torch.full((B, L), self.mask_id, dtype=torch.long, device=device)
        for s in range(steps):
            inp = base.clone()
            inp[:, self.max_ctx:] = block
            logits = self.forward(inp, attn)                    # (B, L, V)
            if temperature > 0:
                probs = torch.softmax(logits / temperature, dim=-1)
                Bb, Ll, Vv = probs.shape
                pred = torch.multinomial(probs.reshape(-1, Vv), 1).reshape(Bb, Ll)
                conf = probs.gather(-1, pred.unsqueeze(-1)).squeeze(-1)
            else:
                conf, pred = torch.softmax(logits, dim=-1).max(dim=-1)  # (B, L)
            # n. di posizioni che restano MASCHERATE dopo questo passo (cosine schedule)
            r = (s + 1) / steps
            n_mask = 0 if s == steps - 1 else int(L * math.cos(r * math.pi / 2))
            new_block = pred.clone()
            if n_mask > 0:                                       # ri-maschera le meno sicure
                worst = torch.topk(conf, n_mask, dim=-1, largest=False).indices
                new_block.scatter_(1, worst, self.mask_id)
            block = new_block
        return block.cpu().tolist()
