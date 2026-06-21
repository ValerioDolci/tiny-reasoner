"""Core: espressione aritmetica in notazione prefissa (S-expression).

AST: un nodo è
  - una foglia: ``int``
  - un nodo interno: tupla ``(op: str, left, right)``

Forma testuale prefissa: ``"(+ (* (+ 3 4) 2) (* 5 6))"``.
Scelta v0 (vedi NOTES): prefisso → precedenza non ambigua, parsing/validità
triviali, future-proof per l'interfaccia col tool-calcolatrice.
"""
import operator

# Operatori ammessi. Default v0: + e * (interi non negativi). - disponibile.
OPS = {
    "+": operator.add,
    "*": operator.mul,
    "-": operator.sub,
}


def is_leaf(node) -> bool:
    """True se il nodo è una foglia (un intero)."""
    return isinstance(node, int)


def evaluate(node, ops=OPS) -> int:
    """Valuta l'espressione (ground truth)."""
    if isinstance(node, int):
        return node
    op, left, right = node
    return ops[op](evaluate(left, ops), evaluate(right, ops))


def render(node) -> str:
    """AST -> stringa prefissa."""
    if isinstance(node, int):
        return str(node)
    op, left, right = node
    return f"({op} {render(left)} {render(right)})"


def tokenize(s: str):
    return s.replace("(", " ( ").replace(")", " ) ").split()


def parse(s: str):
    """Stringa prefissa -> AST. Solleva ValueError su input malformato."""
    toks = tokenize(s)
    pos = 0

    def helper():
        nonlocal pos
        if pos >= len(toks):
            raise ValueError("input troncato")
        tok = toks[pos]
        pos += 1
        if tok == "(":
            if pos >= len(toks):
                raise ValueError("atteso operatore dopo '('")
            op = toks[pos]
            pos += 1
            if op not in OPS:
                raise ValueError(f"operatore sconosciuto: {op!r}")
            left = helper()
            right = helper()
            if pos >= len(toks) or toks[pos] != ")":
                raise ValueError("attesa ')'")
            pos += 1
            return (op, left, right)
        if tok == ")":
            raise ValueError("')' inattesa")
        try:
            return int(tok)  # foglia (anche negativa)
        except ValueError:
            raise ValueError(f"token non valido: {tok!r}")

    node = helper()
    if pos != len(toks):
        raise ValueError("token in eccesso dopo l'espressione")
    return node
