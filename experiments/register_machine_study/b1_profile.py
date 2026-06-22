"""Profilo: DOVE va il tempo dell'SSM vs AR (training vs rollout greedy vs retry4).
Config piena B1.0 (depth 2-4, T~121). Misura s/epoca e costo rollout per dare un ETA reale.
"""
import sys, time, random
import os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import torch, torch.nn as nn
from tiny_reasoner.expr import OPS, evaluate, is_leaf
P = 97
OPS["+"] = lambda a, b: (a + b) % P
OPS["-"] = lambda a, b: (a - b) % P
OPS["*"] = lambda a, b: (a * b) % P
from tiny_reasoner.tokenizer import CharTokenizer
from tiny_reasoner.generator import GenConfig, gen_expr
from tiny_reasoner.reduction import random_trace
from tiny_reasoner.encoding import build_edit_examples, collate_ar
from tiny_reasoner.eval.metrics import rollout_edit, rollout_retry
from tiny_reasoner.model.ar import ARRealizer
from tiny_reasoner.model.ssm import SSMRealizer

dev = "mps" if torch.backends.mps.is_available() else "cpu"
tok = CharTokenizer()
cfg = GenConfig(min_depth=2, max_depth=4, value_range=(0, P - 1), ops=("+", "-"))


def batched(x, b):
    for i in range(0, len(x), b):
        yield x[i:i + b]


def main():
    rng = random.Random(0)
    traces = [random_trace(gen_expr(rng, cfg), rng) for _ in range(2500)]
    tx, spec = build_edit_examples(traces, tok, "site")
    vr = random.Random(1)
    nodes = [gen_expr(vr, cfg) for _ in range(100)]
    ans = [evaluate(n) for n in nodes]
    print(f"esempi {len(tx)} | max_ctx {spec.max_ctx} chunk {spec.chunk_len} | dev {dev}", flush=True)

    for name, M, kw in [("AR ", ARRealizer, {}), ("SSM", SSMRealizer, {"R": 1})]:
        m = M(tok.vocab_size, spec.max_ctx, spec.chunk_len, tok.pad_id, tok.mask_id,
              d_model=128, n_layers=4, **kw).to(dev)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-4)
        lf = nn.CrossEntropyLoss(ignore_index=tok.pad_id)
        # 2 epoche di training -> s/epoca
        t0 = time.time()
        for ep in range(2):
            m.train(); random.Random(ep).shuffle(tx)
            for b in batched(tx, 64):
                inp, attn, tgt = [x.to(dev) for x in collate_ar(b, spec, tok)]
                loss = lf(m(inp, attn).reshape(-1, tok.vocab_size), tgt.reshape(-1))
                opt.zero_grad(); loss.backward(); opt.step()
        s_ep = (time.time() - t0) / 2
        m.eval()
        t0 = time.time(); rollout_edit(m, nodes, ans, tok, dev); s_g = time.time() - t0
        t0 = time.time(); rollout_retry(m, nodes, ans, tok, dev, retries=4, temperature=0.7); s_r = time.time() - t0
        print(f"[{name}] train {s_ep:.1f}s/epoca | rollout greedy(100) {s_g:.1f}s | "
              f"rollout retry4(100) {s_r:.1f}s", flush=True)


if __name__ == "__main__":
    main()
