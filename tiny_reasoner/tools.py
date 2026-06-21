"""Tool deterministici (esecuzione esatta, NON neurale) a disposizione del ragionatore.

Idea neuro-simbolica: il modello SCEGLIE il passo (parte fuzzy), il tool ESEGUE il
calcolo esatto → 100% corretto per costruzione. Qui la calcolatrice.
"""
import operator

_OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul}


def calculator(op: str, a: int, b: int) -> int:
    """Esegue l'operazione in modo esatto (il modello non fa aritmetica)."""
    return _OPS[op](a, b)
