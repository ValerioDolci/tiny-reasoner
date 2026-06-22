"""B1 generator probe — mini-VM a registri bounded, LIVELLO 1 (albero, opcode fissi,
operandi-da-lookup). Valida i DATI prima di ogni modello.

Task: espressione prefissa con FOGLIE SIMBOLICHE; ogni problema ha una TABELLA esterna
(symbol->valore in Z_p) = il TOOL (per-problema, alta entropia → non memorizzabile nei
pesi). Aritmetica mod p. Risposta finale UNICA → metrica globale non falsificabile.

Sanity check (requisiti anti-auto-inganno, Opus):
  1. risposta ~uniforme su Z_p (max-bin ≈ 1/p)
  2. decorrelazione risposta vs superficie (corr con #nodi, profondità ≈ 0)
  3. baseline "solo-struttura" a caso (= max-bin freq ≈ 1/p)
  4. tool load-bearing: ricampiona la tabella → la risposta cambia ~(1-1/p)
Inoltre: distribuzione del numero di Ershov/Sethi-Ullman (registri minimi) = proxy del
pebbling number → la manopola per calibrare "al bordo della capacità".

Run: python3 /tmp/b1_genprobe.py
"""
import random
import math
from collections import Counter

P = 97                      # modulo primo: spazio risposte bounded uniforme, guessing 1/p
OPS = ("+", "-")            # mod-p: + e - preservano l'uniformità (no * per ora)
N_SYMBOLS = 16              # alfabeto tabella per-problema
NAMES = [chr(ord("A") + i) for i in range(N_SYMBOLS)]


def gen_tree(rng, depth, min_left):
    """Albero binario; foglia = ('sym', id). Profondità ragged per variare l'Ershov."""
    force = min_left > 0
    if depth <= 0 or (not force and rng.random() < 0.30):
        return ("sym", rng.randrange(N_SYMBOLS))
    op = rng.choice(OPS)
    return (op, gen_tree(rng, depth - 1, min_left - 1),
                gen_tree(rng, depth - 1, min_left - 1))


def make_table(rng):
    return [rng.randrange(P) for _ in range(N_SYMBOLS)]


def interp(node, table):
    if node[0] == "sym":
        return table[node[1]] % P
    op, l, r = node
    a, b = interp(l, table), interp(r, table)
    return (a + b) % P if op == "+" else (a - b) % P


def ershov(node):                         # Sethi-Ullman: registri minimi per valutare
    if node[0] == "sym":
        return 1
    a, b = ershov(node[1]), ershov(node[2])
    return a + 1 if a == b else max(a, b)


def n_nodes(node):
    return 1 if node[0] == "sym" else 1 + n_nodes(node[1]) + n_nodes(node[2])


def depth_of(node):
    return 0 if node[0] == "sym" else 1 + max(depth_of(node[1]), depth_of(node[2]))


def render(node):
    if node[0] == "sym":
        return NAMES[node[1]]
    return f"({node[0]} {render(node[1])} {render(node[2])})"


def pearson(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    vx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    vy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return cov / (vx * vy) if vx > 0 and vy > 0 else 0.0


def main():
    rng = random.Random(0)
    N = 30000
    MIN_D, MAX_D = 2, 5

    answers, nodes, depths, ershovs = [], [], [], []
    changed = 0
    examples = []
    for i in range(N):
        d = rng.randint(MIN_D, MAX_D)
        tree = gen_tree(rng, d, MIN_D)
        table = make_table(rng)
        ans = interp(tree, table)
        answers.append(ans)
        nodes.append(n_nodes(tree))
        depths.append(depth_of(tree))
        ershovs.append(ershov(tree))
        # tool-ablation: stessa struttura, tabella ricampionata
        ans2 = interp(tree, make_table(rng))
        changed += (ans2 != ans)
        if i < 4:
            examples.append((render(tree), {NAMES[k]: table[k] for k in range(N_SYMBOLS)
                                            if NAMES[k] in render(tree)}, ans, ershov(tree)))

    cnt = Counter(answers)
    maxbin = max(cnt.values()) / N
    minbin = min(cnt[v] for v in range(P)) / N if len(cnt) == P else 0.0
    uni = 1 / P

    print("=" * 64)
    print(f"B1 generator probe — N={N}, p={P}, n_symbols={N_SYMBOLS}, depth∈[{MIN_D},{MAX_D}]")
    print("=" * 64)
    print(f"\n[1] Uniformità risposta su Z_p (atteso 1/p = {uni:.4f})")
    print(f"    max-bin {maxbin:.4f}  min-bin {minbin:.4f}  (bins coperti {len(cnt)}/{P})")
    print(f"\n[2] Decorrelazione risposta ↔ superficie (atteso ~0)")
    print(f"    corr(risposta, #nodi)      = {pearson(answers, nodes):+.4f}")
    print(f"    corr(risposta, profondità) = {pearson(answers, depths):+.4f}")
    print(f"    corr(risposta, ershov)     = {pearson(answers, ershovs):+.4f}")
    print(f"\n[3] Baseline SOLO-STRUTTURA (predici la moda) = {maxbin:.4f}  (chance {uni:.4f})")
    print(f"\n[4] Tool load-bearing: ricampiono la tabella → risposta cambia "
          f"{changed/N:.4f}  (atteso ~{1-uni:.4f})")
    print(f"\n[manopola difficoltà] distribuzione Ershov (registri minimi):")
    ec = Counter(ershovs)
    for k in sorted(ec):
        print(f"    ershov={k}: {100*ec[k]/N:5.1f}%   (n_nodi medi {sum(n for n,e in zip(nodes,ershovs) if e==k)/ec[k]:.1f})")
    print(f"\nEsempi (programma | tabella usata | risposta mod {P} | ershov):")
    for prog, tab, ans, er in examples:
        print(f"  {prog}")
        print(f"     tab={tab}  →  {ans}   (ershov {er})")


if __name__ == "__main__":
    main()
