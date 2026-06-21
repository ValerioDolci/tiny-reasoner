"""Generazione di espressioni aritmetiche casuali.

Manopole di difficoltà (GenConfig): profondità, range delle foglie, operatori,
raggiosità (leaf_prob). Tutto deterministico data una ``random.Random`` seedata.
"""
from dataclasses import dataclass
import random

from .expr import OPS  # noqa: F401  (riferimento per coerenza operatori)


@dataclass(frozen=True)
class GenConfig:
    min_depth: int = 2            # livelli di operatori minimi (almeno su uno spine)
    max_depth: int = 3            # livelli massimi (start piccolo per la v0)
    value_range: tuple = (0, 20)  # range inclusivo delle foglie
    ops: tuple = ("+", "*")       # operatori ammessi
    leaf_prob: float = 0.0        # prob. di troncare un ramo a foglia oltre min_depth


def _gen(rng: random.Random, cfg: GenConfig, depth: int, min_left: int):
    # depth   = livelli di operatori ancora POSSIBILI su questo ramo
    # min_left = livelli di operatori ancora OBBLIGATORI su questo ramo
    force_op = min_left > 0
    if depth <= 0 or (not force_op and rng.random() < cfg.leaf_prob):
        lo, hi = cfg.value_range
        return rng.randint(lo, hi)
    op = rng.choice(cfg.ops)
    left = _gen(rng, cfg, depth - 1, min_left - 1)
    right = _gen(rng, cfg, depth - 1, min_left - 1)
    return (op, left, right)


def gen_expr(rng: random.Random, cfg: GenConfig = GenConfig(), depth=None):
    """Genera un'espressione casuale.

    Con ``leaf_prob == 0`` (default) produce alberi pieni di profondità esatta
    scelta in ``[min_depth, max_depth]``. Con ``leaf_prob > 0`` alberi ragged ma
    con almeno ``min_depth`` livelli lungo uno spine.
    """
    if depth is None:
        depth = rng.randint(cfg.min_depth, cfg.max_depth)
    return _gen(rng, cfg, depth, cfg.min_depth)
