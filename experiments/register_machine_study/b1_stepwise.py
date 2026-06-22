"""B1.0 STEP-WISE mod-p — baseline CORRETTA (model sceglie il sito, il tool calcola).

Riusa l'infra edit collaudata (build_edit_examples / check_edit / rollout_edit) ma in
aritmetica mod-p. Metrica HEADLINE = risposta finale via rollout GREEDY single-shot
(no retry). Retry (harness neuro-simbolico) come numero SEPARATO.
Studente: SSM primario + AR controllo. Per profondità.
"""
import sys, time, random
from collections import defaultdict
import os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import torch, torch.nn as nn

from tiny_reasoner.expr import OPS, evaluate           # OPS mutato in-place → mod-p ovunque
P = 97
OPS["+"] = lambda a, b: (a + b) % P
OPS["-"] = lambda a, b: (a - b) % P
OPS["*"] = lambda a, b: (a * b) % P

from tiny_reasoner.tokenizer import CharTokenizer
from tiny_reasoner.generator import GenConfig, gen_expr
from tiny_reasoner.reduction import random_trace
from tiny_reasoner.encoding import build_edit_examples, collate_ar
from tiny_reasoner.model.ar import ARRealizer
from tiny_reasoner.model.ssm import SSMRealizer
from tiny_reasoner.eval.metrics import rollout_edit, rollout_retry

dev = "mps" if torch.backends.mps.is_available() else "cpu"
tok = CharTokenizer()
cfg = GenConfig(min_depth=2, max_depth=4, value_range=(0, P - 1), ops=("+", "-"))


def batched(x, b):
    for i in range(0, len(x), b):
        yield x[i:i + b]


def depth_of(node):
    return 0 if isinstance(node, int) else 1 + max(depth_of(node[1]), depth_of(node[2]))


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
    model.eval()
    return model


def report(name, model, val_by_d, ans_by_d, all_nodes, all_ans):
    greedy = rollout_edit(model, all_nodes, all_ans, tok, dev)                 # single-shot
    r4 = rollout_retry(model, all_nodes, all_ans, tok, dev, retries=4, temperature=0.7)
    per_d = {}
    for d in sorted(val_by_d):
        per_d[d] = rollout_edit(model, val_by_d[d], ans_by_d[d], tok, dev)
    pd = "  ".join(f"d{d}:{100*per_d[d]:.0f}%(n{len(val_by_d[d])})" for d in sorted(per_d))
    print(f"  [{name}] GREEDY(no-retry) {100*greedy:.1f}%  |  retry4 {100*r4:.1f}%  ||  {pd}", flush=True)


def main():
    t0 = time.time()
    print(f"device={dev} | B1.0 step-wise mod-{P} | depth 2-4", flush=True)
    rng = random.Random(0)
    traces = [random_trace(gen_expr(rng, cfg), rng) for _ in range(2500)]
    tx, spec = build_edit_examples(traces, tok, "site")
    print(f"  vocab {tok.vocab_size} | esempi {len(tx)} | max_ctx {spec.max_ctx} chunk {spec.chunk_len}", flush=True)

    vr = random.Random(1)
    nodes = [gen_expr(vr, cfg) for _ in range(300)]
    ans = [evaluate(n) for n in nodes]
    val_by_d, ans_by_d = defaultdict(list), defaultdict(list)
    for n, a in zip(nodes, ans):
        val_by_d[depth_of(n)].append(n); ans_by_d[depth_of(n)].append(a)

    ar = ARRealizer(tok.vocab_size, spec.max_ctx, spec.chunk_len, tok.pad_id, tok.mask_id,
                    d_model=128, n_layers=4)
    print(f"  AR {sum(p.numel() for p in ar.parameters())/1e6:.2f}M | training...", flush=True)
    train(ar, tx, spec, 25)
    report("AR ", ar, val_by_d, ans_by_d, nodes, ans)

    ssm = SSMRealizer(tok.vocab_size, spec.max_ctx, spec.chunk_len, tok.pad_id, tok.mask_id,
                      d_model=128, n_layers=4, R=1)
    print(f"  SSM {sum(p.numel() for p in ssm.parameters())/1e6:.2f}M | training...", flush=True)
    train(ssm, tx, spec, 16)
    report("SSM", ssm, val_by_d, ans_by_d, nodes, ans)
    print(f"  totale {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
