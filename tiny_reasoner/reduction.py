"""Meccanica di riduzione.

- ``reducible_sites``: tutti i nodi interni del tipo ``(op num num)`` (riducibili ORA)
- ``apply_reduction``: applica una riduzione a un sito
- ``random_trace``: traccia con ordine di riduzione CASUALE (espone la multimodalità)

Un ``site`` è un path dalla radice: tupla di ``'L'``/``'R'``.
"""
from dataclasses import dataclass
import random
from typing import List, Tuple

from .expr import OPS, evaluate, is_leaf

Path = Tuple[str, ...]


def get_at(node, path: Path):
    for d in path:
        node = node[1] if d == "L" else node[2]
    return node


def set_at(node, path: Path, value):
    if not path:
        return value
    op, left, right = node
    if path[0] == "L":
        return (op, set_at(left, path[1:], value), right)
    return (op, left, set_at(right, path[1:], value))


def reducible_sites(node, path: Path = ()) -> List[Path]:
    """Path verso ogni nodo interno con entrambi i figli foglia."""
    if is_leaf(node):
        return []
    _, left, right = node
    sites: List[Path] = []
    if is_leaf(left) and is_leaf(right):
        sites.append(path)
    sites.extend(reducible_sites(left, path + ("L",)))
    sites.extend(reducible_sites(right, path + ("R",)))
    return sites


def apply_reduction(node, path: Path, ops=OPS):
    """Riduce il sito indicato. Ritorna (nuovo_nodo, sottoespr_ridotta, valore)."""
    sub = get_at(node, path)
    op, a, b = sub
    value = ops[op](a, b)
    return set_at(node, path, value), sub, value


@dataclass
class Step:
    from_state: object
    site: Path
    reduced: object   # sottoespressione ridotta (op, a, b)
    value: int
    to_state: object


@dataclass
class Trace:
    initial: object
    steps: List[Step]
    answer: int


def random_trace(node, rng: random.Random, ops=OPS) -> Trace:
    """Riduce ripetutamente un sito CASUALE finché resta un numero."""
    steps: List[Step] = []
    cur = node
    while not is_leaf(cur):
        sites = reducible_sites(cur)
        path = rng.choice(sites)
        new_node, sub, value = apply_reduction(cur, path, ops)
        steps.append(Step(cur, path, sub, value, new_node))
        cur = new_node
    # verifica interna: la risposta coincide con la valutazione diretta
    assert cur == evaluate(node, ops), "trace answer mismatch"
    return Trace(node, steps, cur)
