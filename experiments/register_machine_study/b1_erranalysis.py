"""STEP 1 (Opus): gli errori dell'SSM sono COPIA o SELEZIONE?
A d1 (stato = un solo '(op a b)') non c'è selezione → ogni errore = copia.
Categorizzo per profondità: VALID / MALFORMED / COPY (operando assente nello stato →
cifra mis-copiata) / SELECTION (operandi presenti ma coppia/op sbagliata).
Train veloce (scan vettorizzato), SSM + AR, depth 2-3.
"""
import sys, time, random
from collections import defaultdict, Counter
import os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import torch, torch.nn as nn
from tiny_reasoner.expr import OPS, is_leaf, parse
P = 97
OPS["+"] = lambda a, b: (a + b) % P
OPS["-"] = lambda a, b: (a - b) % P
OPS["*"] = lambda a, b: (a * b) % P
from tiny_reasoner.tokenizer import CharTokenizer
from tiny_reasoner.generator import GenConfig, gen_expr
from tiny_reasoner.reduction import random_trace, reducible_sites, get_at
from tiny_reasoner.encoding import build_edit_examples, collate_ar
from tiny_reasoner.serialize import check_edit, current_state_from_context
from tiny_reasoner.eval.metrics import _decode_chunk
from tiny_reasoner.model.ar import ARRealizer
from tiny_reasoner.model.ssm import SSMRealizer

dev = "mps" if torch.backends.mps.is_available() else "cpu"
tok = CharTokenizer()
cfg = GenConfig(min_depth=2, max_depth=3, value_range=(0, P - 1), ops=("+", "-"))


def batched(x, b):
    for i in range(0, len(x), b):
        yield x[i:i + b]


def depth_of(n):
    return 0 if is_leaf(n) else 1 + max(depth_of(n[1]), depth_of(n[2]))


def leaves(n, acc=None):
    acc = [] if acc is None else acc
    if is_leaf(n):
        acc.append(n)
    else:
        leaves(n[1], acc); leaves(n[2], acc)
    return acc


def categorize(prev, ch):
    if ch is None:
        return "MALFORMED"
    try:
        red = parse(ch[:-1].strip() if ch.endswith(".") else ch)
    except Exception:
        return "MALFORMED"
    if is_leaf(red) or not (is_leaf(red[1]) and is_leaf(red[2])):
        return "MALFORMED"
    sites_vals = [get_at(prev, s) for s in reducible_sites(prev)]
    if red in sites_vals:
        return "VALID"
    lv = leaves(prev)
    op, a, b = red
    if a in lv and b in lv:
        return "SELECTION"        # operandi esistono ma coppia/op non è un sito valido
    return "COPY"                 # almeno un operando NON è nello stato → cifra mis-copiata


def train(model, tx, spec, epochs):
    model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    lf = nn.CrossEntropyLoss(ignore_index=tok.pad_id)
    for ep in range(epochs):
        model.train(); random.Random(ep).shuffle(tx)
        for b in batched(tx, 64):
            inp, attn, tgt = [x.to(dev) for x in collate_ar(b, spec, tok)]
            loss = lf(model(inp, attn).reshape(-1, tok.vocab_size), tgt.reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval(); return model


def analyze(name, m, val):
    by = defaultdict(Counter)
    samples_d1 = []
    for i in range(0, len(val), 128):
        sub = val[i:i + 128]
        preds = m.realize([c for c, _ in sub], dev)
        for (cids, tids), p in zip(sub, preds):
            try:
                prev = current_state_from_context(tok.decode(cids))
            except Exception:
                continue
            d = depth_of(prev)
            ch = _decode_chunk(p, tok)
            cat = categorize(prev, ch)
            by[d][cat] += 1
            if d == 1 and len(samples_d1) < 12:
                from tiny_reasoner.expr import render
                samples_d1.append((render(prev), tok.decode(tids), ch, cat))
    print(f"\n[{name}] categorie errori per profondità dello stato:")
    for d in sorted(by):
        c = by[d]; tot = sum(c.values())
        print(f"  d{d} (n{tot}): VALID {100*c['VALID']/tot:.0f}%  COPY {100*c['COPY']/tot:.0f}%  "
              f"SELECTION {100*c['SELECTION']/tot:.0f}%  MALFORMED {100*c['MALFORMED']/tot:.0f}%")
    if name == "SSM":
        print(f"  --- esempi d1 (stato | target | SSM out | categoria) ---")
        for st, tg, out, cat in samples_d1:
            print(f"    {st:18s} | {tg:14s} | {str(out):14s} | {cat}")


def main():
    t0 = time.time()
    rng = random.Random(0)
    tr = [random_trace(gen_expr(rng, cfg), rng) for _ in range(1500)]
    tx, spec = build_edit_examples(tr, tok, "site")
    vr = random.Random(1)
    vtr = [random_trace(gen_expr(vr, cfg), vr) for _ in range(500)]
    vx, _ = build_edit_examples(vtr, tok, "site")
    print(f"device={dev} | depth 2-3 mod-{P} | esempi {len(tx)} val {len(vx)} | 20ep", flush=True)
    for name, M, kw in [("AR ", ARRealizer, {}), ("SSM", SSMRealizer, {"R": 1})]:
        m = M(tok.vocab_size, spec.max_ctx, spec.chunk_len, tok.pad_id, tok.mask_id,
              d_model=128, n_layers=4, **kw)
        train(m, tx, spec, 20)
        analyze(name.strip(), m, vx)
    print(f"\ntotale {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
