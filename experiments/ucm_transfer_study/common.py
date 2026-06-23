"""UCM-transfer study — utilità comuni (riusa l'infra tiny_reasoner, Regola 1).

Testa se una quantita' linearizzata su UN checkpoint, s_i = ||dV_i/dtheta||^2,
predice lo spread cross-seed Var_seeds(V_i) di comportamenti V_i = log-verosimiglianza
di validita' a uno stato-probe, su un vero Transformer (AR ~0.85M, con simmetria di
permutazione).
"""
import os
import sys
import random

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import torch.nn as nn
import torch.nn.functional as F

from tiny_reasoner.tokenizer import CharTokenizer
from tiny_reasoner.generator import GenConfig, gen_expr
from tiny_reasoner.reduction import random_trace, reducible_sites, get_at
from tiny_reasoner.encoding import build_edit_examples, collate_ar
from tiny_reasoner.expr import render
from tiny_reasoner.model.ar import ARRealizer

DEV = "mps" if torch.backends.mps.is_available() else "cpu"
TOK = CharTokenizer()
CFG = GenConfig(min_depth=2, max_depth=2, ops=("+", "-"))


def _data(n, seed):
    rng = random.Random(seed)
    return [random_trace(gen_expr(rng, CFG), rng) for _ in range(n)]


def _batched(x, b):
    for i in range(0, len(x), b):
        yield x[i:i + b]


def train_seed(seed, epochs=20, bs=32, n_train=2500,
               d_model=128, n_layers=4, n_heads=4):
    """Addestra un AR realizer da un seed. Ritorna (model, spec)."""
    torch.manual_seed(seed)
    tr = _data(n_train, seed)
    tx, spec = build_edit_examples(tr, TOK, "site")
    m = ARRealizer(TOK.vocab_size, spec.max_ctx, spec.chunk_len, TOK.pad_id, TOK.mask_id,
                   d_model=d_model, n_layers=n_layers, n_heads=n_heads).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4)
    lf = nn.CrossEntropyLoss(ignore_index=TOK.pad_id)
    for ep in range(epochs):
        m.train()
        random.Random(ep).shuffle(tx)
        for b in _batched(tx, bs):
            inp, attn, tgt = collate_ar(b, spec, TOK)
            inp, attn, tgt = inp.to(DEV), attn.to(DEV), tgt.to(DEV)
            loss = lf(m(inp, attn).reshape(-1, TOK.vocab_size), tgt.reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
    m.eval()
    return m, spec


def build_probes(n_each=30, seed=1234, max_pool=8000):
    """Costruisce probe-stati etichettati per numero di siti riducibili distinti.

    Ogni probe = {state, context, edits (stringhe edit valide distinte), n_sites}.
    Include stati iniziali (depth-2: 1-2 siti) e stati intermedi delle tracce
    (depth-1: 1 sito) per varieta'. det = 1 edit valido, multi = 2+.
    """
    rng = random.Random(seed)
    det, multi = [], []
    seen = set()
    for _ in range(max_pool):
        node = gen_expr(rng, CFG)
        states = [node]
        tr = random_trace(node, rng)
        states += [st.from_state for st in tr.steps]
        for st in states:
            sites = reducible_sites(st)
            if not sites:
                continue
            edits = sorted({render(get_at(st, s)) + " ." for s in sites})
            ctx = render(st) + " .\n"
            if ctx in seen:
                continue
            seen.add(ctx)
            rec = {"state": st, "context": ctx, "edits": edits, "n_sites": len(edits)}
            if len(edits) == 1 and len(det) < n_each:
                det.append(rec)
            elif len(edits) >= 2 and len(multi) < n_each:
                multi.append(rec)
        if len(det) >= n_each and len(multi) >= n_each:
            break
    return det + multi


def _fits(spec, probe):
    """True se context e tutti gli edit entrano in (max_ctx, chunk_len)."""
    if len(TOK.encode(probe["context"])) > spec.max_ctx:
        return False
    return all(len(TOK.encode(e)) <= spec.chunk_len for e in probe["edits"])


def filter_probes(spec, probes):
    return [p for p in probes if _fits(spec, p)]


def readout_V(model, spec, probe):
    """V_i = log(prob-mass sugli edit validi) = logsumexp_j log p(edit_j | context).

    Differenziabile rispetto ai pesi del modello.
    """
    cids = TOK.encode(probe["context"])
    rows = [(cids, TOK.encode(e)) for e in probe["edits"]]
    inp, attn, tgt = collate_ar(rows, spec, TOK)
    inp, attn, tgt = inp.to(DEV), attn.to(DEV), tgt.to(DEV)
    logits = model(inp, attn)                       # (n_edits, chunk_len, V)
    logp = F.log_softmax(logits, dim=-1)
    mask = (tgt != TOK.pad_id).float()
    tok_lp = logp.gather(-1, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)  # (n, chunk_len)
    seq_lp = (tok_lp * mask).sum(dim=1)             # (n_edits,)
    return torch.logsumexp(seq_lp, dim=0)           # scalare


@torch.no_grad()
def eval_V(model, spec, probe):
    """Valore di V_i (no grad) — usato per il target cross-seed."""
    return float(readout_V(model, spec, probe))


def grad_norm_sq(model, spec, probe):
    """Predittore single-checkpoint: s_i = ||dV_i/dtheta||^2 (isotropo).

    Ritorna (s_i, V_i_value).
    """
    params = [p for p in model.parameters() if p.requires_grad]
    V = readout_V(model, spec, probe)
    g = torch.autograd.grad(V, params, retain_graph=False, create_graph=False)
    s = float(sum((gi.detach() ** 2).sum() for gi in g))
    return s, float(V.detach())
