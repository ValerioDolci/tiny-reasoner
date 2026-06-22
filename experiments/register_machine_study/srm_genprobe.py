"""STEP 2a — generatore "macchina a registri STREAMING" + sanity (no modelli).

Programma = stream di istruzioni (le passate NON si rivedono):
  ('lookup', K, dst)            dst <- table[K]              (tool: tabella esterna)
  ('op', op, src1, src2, dst)   dst <- (src1 op src2) % p    (tool: aritmetica)
W accumulatori seminati presto + aggiornati lungo lo stream + fold finale → la risposta
dipende da valori scritti PRESTO (ritenzione). Registri = stato bounded.

Sanity: [1] risposta uniforme Z_p; [2] decorrelazione vs superficie (L, #lookup, W);
[3] tool load-bearing (ricampiona tabella → cambia); [4] RITENZIONE: baseline che vede
solo le ultime-k istruzioni deve stare ~a caso; [5] stato bounded (max registri vivi ≤ R).
"""
import random, math
from collections import Counter

P = 97
OPS = {"+": lambda a, b: (a + b) % P, "-": lambda a, b: (a - b) % P}
N_SYMBOLS = 20
R_REGS = 8


def gen_program(rng, n_updates, W):
    """Ritorna (instrs, out_reg). Registri 0..W-1 = accumulatori; W.. = scratch."""
    instrs = []
    accs = list(range(W))
    scratch = list(range(W, R_REGS))
    for a in accs:                                   # semina accumulatori (presto!)
        instrs.append(("lookup", rng.randrange(N_SYMBOLS), a))
    for _ in range(n_updates):                       # corpo: aggiorna un accumulatore
        a = rng.choice(accs)
        s = rng.choice(scratch)
        instrs.append(("lookup", rng.randrange(N_SYMBOLS), s))
        instrs.append(("op", rng.choice(list(OPS)), a, s, a))
        if rng.random() < 0.3:                        # distrattore: lookup mai usato
            instrs.append(("lookup", rng.randrange(N_SYMBOLS), rng.choice(scratch)))
    out = accs[0]                                     # fold finale degli accumulatori
    for a in accs[1:]:
        instrs.append(("op", rng.choice(list(OPS)), out, a, out))
    return instrs, out


def execute(instrs, out_reg, table, start=0):
    """Esegue dallo step `start` (registri non assegnati = 0). Ritorna valore di out_reg."""
    reg = [0] * R_REGS
    live = 0
    seen = set()
    for k, ins in enumerate(instrs):
        if k < start:
            continue
        if ins[0] == "lookup":
            _, K, dst = ins
            reg[dst] = table[K] % P
            seen.add(dst)
        else:
            _, op, s1, s2, dst = ins
            reg[dst] = OPS[op](reg[s1], reg[s2])
            seen.add(dst)
        live = max(live, len(seen))
    return reg[out_reg], live


def make_table(rng):
    return [rng.randrange(P) for _ in range(N_SYMBOLS)]


def pearson(xs, ys):
    n = len(xs); mx = sum(xs) / n; my = sum(ys) / n
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    vx = math.sqrt(sum((x - mx) ** 2 for x in xs)); vy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return cov / (vx * vy) if vx > 0 and vy > 0 else 0.0


def main():
    rng = random.Random(0)
    N = 20000
    answers, Ls, nlk, Ws, lives = [], [], [], [], []
    changed_tab = 0
    recency_changed = {2: 0, 4: 0}     # baseline: vede solo ultime-k istruzioni
    examples = []
    for i in range(N):
        W = rng.randint(2, 3)
        nu = rng.randint(2, 8)
        instrs, out = gen_program(rng, nu, W)
        table = make_table(rng)
        ans, live = execute(instrs, out, table)
        answers.append(ans); Ls.append(len(instrs)); Ws.append(W); lives.append(live)
        nlk.append(sum(1 for x in instrs if x[0] == "lookup"))
        if execute(instrs, out, make_table(rng))[0] != ans:
            changed_tab += 1
        for k in recency_changed:                       # ignora tutte tranne ultime-k
            if execute(instrs, out, table, start=max(0, len(instrs) - k))[0] != ans:
                recency_changed[k] += 1
        if i < 3:
            examples.append((instrs, out, ans))

    cnt = Counter(answers); uni = 1 / P
    print("=" * 66)
    print(f"SRM generator — N={N} p={P} regs={R_REGS} syms={N_SYMBOLS}")
    print("=" * 66)
    print(f"[1] uniformità risposta: max-bin {max(cnt.values())/N:.4f} min-bin "
          f"{min(cnt[v] for v in range(P))/N:.4f}  (atteso 1/p={uni:.4f}, bins {len(cnt)}/{P})")
    print(f"[2] decorrelazione: corr(ris,L)={pearson(answers,Ls):+.4f}  "
          f"corr(ris,#lookup)={pearson(answers,nlk):+.4f}  corr(ris,W)={pearson(answers,Ws):+.4f}")
    print(f"[3] tool load-bearing: ricampiono tabella → risposta cambia {changed_tab/N:.4f} (atteso ~{1-uni:.4f})")
    print(f"[4] RITENZIONE: baseline 'solo ultime-k istruzioni' → risposta diversa dalla vera:")
    for k in sorted(recency_changed):
        print(f"      ultime-{k}: cambia {recency_changed[k]/N:.4f}  (alto = DEVI trattenere il passato)")
    print(f"[5] stato bounded: max registri vivi = {max(lives)} (≤ R={R_REGS}); "
          f"len stream: min {min(Ls)} max {max(Ls)} medio {sum(Ls)/N:.1f}")
    print(f"\nesempio programma (W,out):")
    instrs, out, ans = examples[0]
    for k, ins in enumerate(instrs):
        print(f"   {k:2d}: {ins}")
    print(f"   output reg{out}  →  {ans}")


if __name__ == "__main__":
    main()
