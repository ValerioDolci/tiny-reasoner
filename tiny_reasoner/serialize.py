"""Serializzazione (state-rewrite, prefisso) e validazione INDIPENDENTE delle tracce.

Formato testuale (una traccia = più righe, ogni riga finisce con ``' .'`` = EOC):

    (+ (* (+ 3 4) 2) (* 5 6)) .
    (+ 3 4) = 7 ; (+ (* 7 2) (* 5 6)) .
    ...
    (+ 14 30) = 44 ; 44 .

Riga 0 = stato iniziale. Ogni passo = ``<ridotta> = <valore> ; <nuovo_stato> .``.
La traccia termina quando il nuovo stato è un numero (= la risposta).

``check_single_step`` è il mattone condiviso: lo usano sia ``validate_trace_text``
(traccia intera) sia la metrica step-validity sugli output del modello (cattura i
passi "frankenstein" da mode-blending).
"""
from dataclasses import dataclass
from typing import Optional, Tuple

from .expr import OPS, evaluate, is_leaf, parse, render
from .reduction import Trace, reducible_sites, get_at, set_at


def serialize_trace(trace: Trace) -> str:
    lines = [render(trace.initial) + " ."]
    for st in trace.steps:
        lines.append(f"{render(st.reduced)} = {st.value} ; {render(st.to_state)} .")
    return "\n".join(lines)


@dataclass
class Validation:
    ok: bool
    n_steps: int
    answer: Optional[int]
    error: Optional[str] = None


def _strip_eoc(line: str) -> str:
    line = line.strip()
    if not line.endswith("."):
        raise ValueError(f"manca EOC '.' nella riga: {line!r}")
    return line[:-1].strip()


def check_single_step(prev, step_text: str, ops=OPS) -> Tuple[bool, Optional[object]]:
    """Verifica UN passo ``ridotta = val ; new_state .`` rispetto a ``prev``.

    Ritorna ``(ok, new_state_node | None)``. Controlla: (a) la sottoespressione è
    ``(op num num)`` e il valore è corretto; (b) esiste un sito riducibile di
    ``prev`` che, sostituito col valore, dà ESATTAMENTE il nuovo stato dichiarato.
    """
    try:
        body = _strip_eoc(step_text)
    except ValueError:
        return False, None
    if ";" not in body:
        return False, None
    left, new_state_str = body.split(";", 1)
    if "=" not in left:
        return False, None
    reduced_str, value_str = left.split("=", 1)
    try:
        reduced = parse(reduced_str.strip())
        value = int(value_str.strip())
        new_state = parse(new_state_str.strip())
    except (ValueError, KeyError):
        return False, None
    if is_leaf(reduced) or not (is_leaf(reduced[1]) and is_leaf(reduced[2])):
        return False, None
    op, a, b = reduced
    if op not in ops or ops[op](a, b) != value:
        return False, None
    for site in reducible_sites(prev):
        if get_at(prev, site) == reduced and set_at(prev, site, value) == new_state:
            return True, new_state
    return False, None


def validate_trace_text(text: str, ops=OPS) -> Validation:
    """Verifica indipendente di una traccia testuale completa."""
    try:
        lines = [ln for ln in (l.strip() for l in text.strip().splitlines()) if ln]
        if not lines:
            return Validation(False, 0, None, "traccia vuota")
        initial = parse(_strip_eoc(lines[0]))
        prev = initial
        n_steps = 0
        for raw in lines[1:]:
            ok, new_state = check_single_step(prev, raw, ops)
            if not ok:
                return Validation(False, n_steps, None, f"passo non valido: {raw!r}")
            prev = new_state
            n_steps += 1
        if not is_leaf(prev):
            return Validation(False, n_steps, None, "stato finale non numerico")
        if prev != evaluate(initial, ops):
            return Validation(False, n_steps, prev, "risposta finale errata")
        return Validation(True, n_steps, prev, None)
    except Exception as e:
        return Validation(False, 0, None, f"{type(e).__name__}: {e}")


def current_state_from_context(context_text: str, ops=OPS):
    """Ricostruisce lo stato corrente (nodo) dall'ultima riga del contesto."""
    lines = [l.strip() for l in context_text.strip().splitlines() if l.strip()]
    body = _strip_eoc(lines[-1])
    if ";" in body:                       # riga di passo: stato = parte dopo ';'
        body = body.split(";", 1)[1].strip()
    return parse(body)


def check_reduction_only(prev, step_text: str, ops=OPS) -> bool:
    """Valida SOLO la riduzione ``(op a b) = v`` (sito legale + valore corretto),
    ignorando la copia dello stato. Isola il segnale di multimodalità dal peso
    della ri-scrittura dello stato."""
    try:
        body = _strip_eoc(step_text)
    except ValueError:
        return False
    left = body.split(";", 1)[0]
    if "=" not in left:
        return False
    rs, vs = left.split("=", 1)
    try:
        reduced = parse(rs.strip())
        value = int(vs.strip())
    except (ValueError, KeyError):
        return False
    if is_leaf(reduced) or not (is_leaf(reduced[1]) and is_leaf(reduced[2])):
        return False
    op, a, b = reduced
    if op not in ops or ops[op](a, b) != value:
        return False
    return any(get_at(prev, s) == reduced for s in reducible_sites(prev))


def check_edit(prev, edit_text, mode="site", ops=OPS):
    """Valida un EDIT generato e APPLICA la riduzione nel codice.

    mode='site'  → ``(op a b) .``      : la sottoespressione è un sito legale di prev.
    mode='val'   → ``(op a b) = v .``  : sito legale + valore corretto.
    Ritorna ``(ok, new_state | None)`` — il nuovo stato è calcolato dal CODICE (niente
    ricopiatura a carico del modello).
    """
    try:
        body = _strip_eoc(edit_text)
    except ValueError:
        return False, None
    value = None
    if mode == "val":
        if "=" not in body:
            return False, None
        rs, vs = body.split("=", 1)
        try:
            reduced = parse(rs.strip())
            value = int(vs.strip())
        except (ValueError, KeyError):
            return False, None
    else:
        try:
            reduced = parse(body.strip())
        except (ValueError, KeyError):
            return False, None
    if is_leaf(reduced) or not (is_leaf(reduced[1]) and is_leaf(reduced[2])):
        return False, None
    op, a, b = reduced
    if op not in ops:
        return False, None
    true_val = ops[op](a, b)
    if mode == "val" and value != true_val:
        return False, None
    sites = [s for s in reducible_sites(prev) if get_at(prev, s) == reduced]
    if not sites:
        return False, None
    return True, set_at(prev, sites[0], true_val)
