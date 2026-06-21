"""Costruzione dataset: genera tracce, le serializza (JSONL + TXT). CLI inclusa.

Esempio:
    python -m tiny_reasoner.dataset --n 200 --seed 0 --max-depth 3 \\
        --out data.jsonl --txt data.txt --show 4
"""
import argparse
import json
import random
import statistics

from .expr import evaluate, render
from .generator import GenConfig, gen_expr
from .reduction import random_trace, Trace
from .serialize import serialize_trace, validate_trace_text


def trace_to_record(tr: Trace) -> dict:
    return {
        "initial": render(tr.initial),
        "answer": tr.answer,
        "n_steps": len(tr.steps),
        "text": serialize_trace(tr),
    }


def generate_dataset(n: int, cfg: GenConfig, seed: int = 0, verify: bool = True):
    rng = random.Random(seed)
    records = []
    for _ in range(n):
        node = gen_expr(rng, cfg)
        tr = random_trace(node, rng)
        rec = trace_to_record(tr)
        if verify:
            v = validate_trace_text(rec["text"])
            assert v.ok, f"self-check fallito: {v.error}\n{rec['text']}"
            assert v.answer == tr.answer == evaluate(node)
        records.append(rec)
    return records


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Genera dataset di tracce di riduzione (notazione prefissa).")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-depth", type=int, default=GenConfig.min_depth)
    ap.add_argument("--max-depth", type=int, default=GenConfig.max_depth)
    ap.add_argument("--lo", type=int, default=0)
    ap.add_argument("--hi", type=int, default=20)
    ap.add_argument("--ops", type=str, default="+*", help="es. '+*' oppure '+*-'")
    ap.add_argument("--out", type=str, default=None, help="path JSONL di output")
    ap.add_argument("--txt", type=str, default=None, help="path TXT leggibile")
    ap.add_argument("--show", type=int, default=0, help="stampa le prime N tracce")
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args(argv)

    cfg = GenConfig(
        min_depth=args.min_depth,
        max_depth=args.max_depth,
        value_range=(args.lo, args.hi),
        ops=tuple(args.ops),
    )
    records = generate_dataset(args.n, cfg, seed=args.seed, verify=not args.no_verify)

    if args.out:
        with open(args.out, "w") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    if args.txt:
        with open(args.txt, "w") as f:
            for rec in records:
                f.write(rec["text"] + "\n\n")
    for rec in records[:args.show]:
        print(f"# initial={rec['initial']}  answer={rec['answer']}  steps={rec['n_steps']}")
        print(rec["text"])
        print()

    steps = [r["n_steps"] for r in records]
    print(f"[ok] {len(records)} tracce | steps min/median/max = "
          f"{min(steps)}/{int(statistics.median(steps))}/{max(steps)} | "
          f"verify={'off' if args.no_verify else 'on'}")


if __name__ == "__main__":
    main()
