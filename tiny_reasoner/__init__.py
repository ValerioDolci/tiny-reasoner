"""tiny-reasoner — micro-lab di ragionamento.

Track A v0: riduzione di espressioni aritmetiche in notazione prefissa
(S-expression), ordine di riduzione libero (multimodale), formato state-rewrite.
Vedi NOTES.md per il design.
"""
from .expr import OPS, evaluate, render, parse, is_leaf
from .generator import GenConfig, gen_expr
from .reduction import (
    Trace, Step, random_trace, reducible_sites, apply_reduction, get_at, set_at,
)
from .serialize import serialize_trace, validate_trace_text, Validation
from .tokenizer import Tokenizer, CharTokenizer, MATH_CHARSET, SPECIALS

__all__ = [
    "OPS", "evaluate", "render", "parse", "is_leaf",
    "GenConfig", "gen_expr",
    "Trace", "Step", "random_trace", "reducible_sites", "apply_reduction",
    "get_at", "set_at",
    "serialize_trace", "validate_trace_text", "Validation",
    "Tokenizer", "CharTokenizer", "MATH_CHARSET", "SPECIALS",
]
