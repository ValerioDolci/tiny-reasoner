"""Bridge traccia testuale <-> tensori per il realizzatore a chunk.

Formulazione (vedi NOTES): **AR tra i chunk, parallelo dentro il chunk**.
Un esempio = ``(contesto = chunk precedenti, target = chunk successivo)``.
Il modello vede ``[contesto (right-pad a max_ctx) ; L×<mask>]`` e predice gli L
token del chunk IN PARALLELO. Il blocco mask sta a posizioni fisse
``[max_ctx : max_ctx+L]`` (il "buco" di padding tra contesto e blocco è ignorato
dall'attention) → posizioni target costanti, loss/gather banali.
"""
from dataclasses import dataclass
from typing import List, Tuple

import torch

from .tokenizer import CharTokenizer


def split_chunks(trace_text: str) -> List[str]:
    """Righe non vuote = chunk. chunk[0] = stato iniziale; chunk[1:] = passi."""
    return [ln for ln in trace_text.split("\n") if ln.strip()]


@dataclass
class EncodingSpec:
    max_ctx: int
    chunk_len: int


def build_examples(trace_texts, tokenizer, markov=True):
    """Costruisce gli esempi (context_ids, target_ids) e lo spec (max_ctx, chunk_len).

    markov=True (default): il contesto è SOLO lo stato corrente — il task è
    memoryless (il prossimo passo dipende solo dallo stato, non dalla storia) →
    sequenze molto più corte. markov=False: contesto = intera storia dei passi.
    target = chunk successivo. context include il ``'\\n'`` finale.
    """
    examples = []
    max_ctx = 0
    chunk_len = 0
    for text in trace_texts:
        chunks = split_chunks(text)
        for i in range(1, len(chunks)):
            if markov:
                if i == 1:
                    state_line = chunks[0]
                else:
                    body = chunks[i - 1]
                    body = body[:-1] if body.rstrip().endswith(".") else body
                    state_line = body.split(";", 1)[1].strip() + " ."
                context = state_line + "\n"
            else:
                context = "\n".join(chunks[:i]) + "\n"
            target = chunks[i]
            cids = tokenizer.encode(context)
            tids = tokenizer.encode(target)
            examples.append((cids, tids))
            max_ctx = max(max_ctx, len(cids))
            chunk_len = max(chunk_len, len(tids))
    return examples, EncodingSpec(max_ctx=max_ctx, chunk_len=chunk_len)


def collate(batch, spec: EncodingSpec, tokenizer: CharTokenizer):
    """batch: lista di (context_ids, target_ids) -> (input_ids, attn_mask, target).

    input_ids (B, max_ctx+L): contesto right-pad + blocco di L ``<mask>``.
    attn_mask (B, max_ctx+L) bool: True dove attendere (contesto reale + blocco mask).
    target    (B, L): token del chunk, pad oltre la lunghezza (ignorato in loss).
    """
    B = len(batch)
    S = spec.max_ctx + spec.chunk_len
    pad = tokenizer.pad_id
    inp = torch.full((B, S), pad, dtype=torch.long)
    attn = torch.zeros((B, S), dtype=torch.bool)
    tgt = torch.full((B, spec.chunk_len), pad, dtype=torch.long)
    for i, (cids, tids) in enumerate(batch):
        c = cids[-spec.max_ctx:]
        inp[i, :len(c)] = torch.tensor(c, dtype=torch.long)
        attn[i, :len(c)] = True
        inp[i, spec.max_ctx:] = tokenizer.mask_id
        attn[i, spec.max_ctx:] = True
        t = tids[:spec.chunk_len]
        tgt[i, :len(t)] = torch.tensor(t, dtype=torch.long)
    return inp, attn, tgt


def collate_diffusion(batch, spec: EncodingSpec, tokenizer: CharTokenizer, rng):
    """Come `collate` ma per il training a diffusion: nel blocco del chunk si
    maschera solo una FRAZIONE casuale dei token (gli altri restano rivelati); la
    loss è solo sui mascherati → il modello impara a COORDINARE i token.
    (`collate` = caso limite "100% mascherato" = one-shot.)
    """
    B = len(batch)
    S = spec.max_ctx + spec.chunk_len
    pad, mask = tokenizer.pad_id, tokenizer.mask_id
    inp = torch.full((B, S), pad, dtype=torch.long)
    attn = torch.zeros((B, S), dtype=torch.bool)
    tgt = torch.full((B, spec.chunk_len), pad, dtype=torch.long)
    for i, (cids, tids) in enumerate(batch):
        c = cids[-spec.max_ctx:]
        inp[i, :len(c)] = torch.tensor(c, dtype=torch.long)
        attn[i, :len(c)] = True
        # blocco: TUTTO atteso e di default <mask> (COERENTE con l'inferenza!)
        inp[i, spec.max_ctx:] = mask
        attn[i, spec.max_ctx:] = True
        t = tids[:spec.chunk_len]
        p = rng.random() * 0.9 + 0.1          # frazione mascherata in [0.1, 1.0]
        any_masked = False
        for j in range(len(t)):
            if rng.random() < p:
                tgt[i, j] = t[j]              # mascherato → da predire (inp resta <mask>)
                any_masked = True
            else:
                inp[i, spec.max_ctx + j] = t[j]   # rivelato
        if not any_masked and len(t) > 0:
            j = rng.randrange(len(t))
            tgt[i, j] = t[j]
    return inp, attn, tgt


def build_edit_examples(traces, tokenizer, mode="site"):
    """Formato EDIT: il target è SOLO la riduzione scelta (niente ri-copiatura dello
    stato). mode='site' → ``(op a b) .`` ; mode='val' → ``(op a b) = v .``.
    Contesto = stato corrente (markov). `traces` = lista di Trace.
    """
    from .expr import render
    examples = []
    max_ctx = 0
    chunk_len = 0
    for tr in traces:
        for st in tr.steps:
            context = render(st.from_state) + " .\n"
            if mode == "val":
                target = f"{render(st.reduced)} = {st.value} ."
            else:
                target = render(st.reduced) + " ."
            cids = tokenizer.encode(context)
            tids = tokenizer.encode(target)
            examples.append((cids, tids))
            max_ctx = max(max_ctx, len(cids))
            chunk_len = max(chunk_len, len(tids))
    return examples, EncodingSpec(max_ctx=max_ctx, chunk_len=chunk_len)


def collate_ar(batch, spec: EncodingSpec, tokenizer: CharTokenizer):
    """Collate AUTOREGRESSIVO (teacher forcing): input = [context ; target] con i
    token-target nel blocco; il modello (causale) predice il token successivo. Stessa
    convenzione di posizioni dei realizzatori paralleli (blocco a [max_ctx:])."""
    B = len(batch)
    S = spec.max_ctx + spec.chunk_len
    pad = tokenizer.pad_id
    inp = torch.full((B, S), pad, dtype=torch.long)
    attn = torch.zeros((B, S), dtype=torch.bool)
    tgt = torch.full((B, spec.chunk_len), pad, dtype=torch.long)
    for i, (cids, tids) in enumerate(batch):
        c = cids[-spec.max_ctx:]
        inp[i, :len(c)] = torch.tensor(c, dtype=torch.long)
        attn[i, :len(c)] = True
        t = tids[:spec.chunk_len]
        inp[i, spec.max_ctx:spec.max_ctx + len(t)] = torch.tensor(t, dtype=torch.long)
        attn[i, spec.max_ctx:spec.max_ctx + len(t)] = True
        tgt[i, :len(t)] = torch.tensor(t, dtype=torch.long)
    return inp, attn, tgt
