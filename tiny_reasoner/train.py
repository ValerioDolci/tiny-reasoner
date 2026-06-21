"""Training dei realizzatori (one-shot / diffusion) su formato STATE-REWRITE o EDIT.

Formati:
  --format rewrite    : il modello riscrive tutto lo stato (vecchio, ha il copy-burden).
  --format edit_site  : il modello emette SOLO la riduzione "(op a b) ." (default); il
                        codice calcola il valore e applica la sostituzione. Isola la
                        scelta del sito (multimodalità): niente copia, niente aritmetica.
  --format edit_val   : "(op a b) = v ." — scelta del sito + aritmetica, ma niente copia.
"""
import argparse
import random
import time

import torch
import torch.nn as nn

from .generator import GenConfig, gen_expr
from .reduction import random_trace
from .serialize import serialize_trace
from .expr import evaluate, render
from .tokenizer import CharTokenizer
from .encoding import build_examples, build_edit_examples, collate, collate_diffusion
from .model.oneshot import OneShotRealizer
from .model.diffusion import DiffusionRealizer
from .eval.metrics import (teacher_forced_accuracy, rollout_score, single_step_metrics,
                           single_step_edit, rollout_edit, dump_samples)


def pick_device(name):
    if name != "auto":
        return name
    return "mps" if torch.backends.mps.is_available() else "cpu"


def make_data(n, cfg, seed):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        node = gen_expr(rng, cfg)
        out.append((node, random_trace(node, rng)))
    return out


def batched(items, bs):
    for i in range(0, len(items), bs):
        yield items[i:i + bs]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--realizer", choices=["oneshot", "diffusion"], default="oneshot")
    ap.add_argument("--format", choices=["rewrite", "edit_site", "edit_val"], default="edit_site")
    ap.add_argument("--diffusion-steps", type=int, default=16)
    ap.add_argument("--full-history", action="store_true")
    ap.add_argument("--n-train", type=int, default=2500)
    ap.add_argument("--n-val", type=int, default=300)
    ap.add_argument("--min-depth", type=int, default=2)
    ap.add_argument("--max-depth", type=int, default=2)
    ap.add_argument("--ops", type=str, default="+-")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    markov = not args.full_history
    edit = args.format != "rewrite"
    mode = "val" if args.format == "edit_val" else "site"
    cfg = GenConfig(min_depth=args.min_depth, max_depth=args.max_depth, ops=tuple(args.ops))

    train_data = make_data(args.n_train, cfg, args.seed)
    val_data = make_data(args.n_val, cfg, args.seed + 1)

    tok = CharTokenizer()
    if edit:
        train_ex, spec = build_edit_examples([tr for _, tr in train_data], tok, mode)
        val_ex, _ = build_edit_examples([tr for _, tr in val_data], tok, mode)
    else:
        train_ex, spec = build_examples([serialize_trace(tr) for _, tr in train_data], tok, markov=markov)
        val_ex, _ = build_examples([serialize_trace(tr) for _, tr in val_data], tok, markov=markov)
    print(f"realizer={args.realizer} format={args.format} device={device} | vocab={tok.vocab_size} | "
          f"max_ctx={spec.max_ctx} chunk_len={spec.chunk_len} | train_ex={len(train_ex)} val_ex={len(val_ex)}")

    Model = DiffusionRealizer if args.realizer == "diffusion" else OneShotRealizer
    model = Model(tok.vocab_size, spec.max_ctx, spec.chunk_len, tok.pad_id, tok.mask_id,
                  d_model=args.d_model, n_layers=args.n_layers, n_heads=args.n_heads).to(device)
    print(f"params={sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    lossf = nn.CrossEntropyLoss(ignore_index=tok.pad_id)
    crng = random.Random(args.seed + 7)

    def make_batch(b):
        if args.realizer == "diffusion":
            return collate_diffusion(b, spec, tok, crng)
        return collate(b, spec, tok)

    val_batches = [collate(b, spec, tok) for b in batched(val_ex, args.batch_size)]

    for ep in range(args.epochs):
        model.train()
        random.Random(ep).shuffle(train_ex)
        t0, tot, nb = time.time(), 0.0, 0
        for b in batched(train_ex, args.batch_size):
            inp, attn, tgt = make_batch(b)
            inp, attn, tgt = inp.to(device), attn.to(device), tgt.to(device)
            logits = model(inp, attn)
            loss = lossf(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
            nb += 1
        tf = teacher_forced_accuracy(model, val_batches, device)
        print(f"epoch {ep + 1}/{args.epochs} | loss={tot / max(nb, 1):.4f} | "
              f"TF chunk-acc={tf:.3f} | {time.time() - t0:.1f}s")

    if edit:
        rv = single_step_edit(model, val_ex, tok, device, mode)
        nodes = [n for n, _ in val_data]
        answers = [evaluate(n) for n in nodes]
        fa = rollout_edit(model, nodes, answers, tok, device, mode)
        print(f"[EDIT {args.format}] reduction-validity={rv:.3f} | final-answer acc={fa:.3f}")
    else:
        inits = [render(n) + " ." for n, _ in val_data]
        answers = [evaluate(n) for n, _ in val_data]
        sc = rollout_score(model, inits, answers, tok, device, max_steps=16)
        ss = single_step_metrics(model, val_ex, tok, device)
        print(f"[ROLLOUT {args.realizer}] final-answer acc={sc['final_answer_acc']:.3f} | "
              f"step-validity={sc['step_validity']:.3f}")
        print(f"[SINGLE-STEP] reduction-validity={ss['reduction_validity']:.3f} | "
              f"full-step-validity={ss['full_step_validity']:.3f}")

    print("[SAMPLES] (ultima riga contesto | VERO | GENERATO)")
    for ctx, true, gen in dump_samples(model, val_ex, tok, device, k=6):
        print(f"  ctx : {ctx}")
        print(f"  true: {true}")
        print(f"  gen : {gen}")
        print()

    ckpt = f"/tmp/tr_{args.realizer}_{args.format}.pt"
    torch.save({"model": model.state_dict(), "max_ctx": spec.max_ctx,
                "chunk_len": spec.chunk_len, "vocab": tok.vocab_size}, ckpt)
    print(f"[ckpt] salvato {ckpt}")


if __name__ == "__main__":
    main()
