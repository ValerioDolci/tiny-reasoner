"""Metriche del realizzatore.

- ``teacher_forced_accuracy``: chunk predetti ESATTAMENTE (posizioni non-pad), in TF.
- ``rollout_score``: genera la traccia passo-passo (in batch, in lockstep) e calcola
  **final-answer accuracy** e **step-validity** riusando ``check_single_step``.
"""
import torch

from ..expr import is_leaf, parse, render
from ..serialize import check_single_step


def teacher_forced_accuracy(model, batches, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for inp, attn, tgt in batches:
            pred = model(inp.to(device), attn.to(device)).argmax(-1).cpu()
            for b in range(tgt.size(0)):
                mask = tgt[b] != model.pad_id
                correct += int(torch.equal(pred[b][mask], tgt[b][mask]))
                total += 1
    return correct / max(total, 1)


def _decode_chunk(pred_ids, tokenizer):
    """Argmax -> testo (speciali saltati), tagliato al primo EOC '.' incluso."""
    text = tokenizer.decode(pred_ids)
    dot = text.find(".")
    return None if dot == -1 else text[:dot + 1].strip()


def _initial_node(init_text):
    core = init_text[:-1].strip() if init_text.rstrip().endswith(".") else init_text
    return parse(core)


def rollout_score(model, initial_texts, answers, tokenizer, device, max_steps=16):
    """Rollout generativo in lockstep su tutti gli stati iniziali."""
    model.eval()
    N = len(initial_texts)
    prev, context, alive, final = [], [], [], [None] * N
    step_valid = [0] * N
    step_total = [0] * N
    for t in initial_texts:
        try:
            prev.append(_initial_node(t))
            context.append(t + "\n")
            alive.append(True)
        except Exception:
            prev.append(None)
            context.append(t + "\n")
            alive.append(False)

    for _ in range(max_steps):
        idx = [i for i in range(N) if alive[i]]
        if not idx:
            break
        ctxs = [tokenizer.encode(context[i]) for i in idx]
        preds = model.realize(ctxs, device)
        for j, i in enumerate(idx):
            chunk = _decode_chunk(preds[j], tokenizer)
            step_total[i] += 1
            if chunk is None:
                alive[i] = False
                continue
            ok, new_state = check_single_step(prev[i], chunk)
            if not ok:
                alive[i] = False
                continue
            step_valid[i] += 1
            prev[i] = new_state
            context[i] = render(new_state) + " .\n"   # markov: solo lo stato corrente
            if is_leaf(new_state):
                final[i] = new_state
                alive[i] = False

    solved = sum(1 for i in range(N) if final[i] is not None and final[i] == answers[i])
    return {
        "final_answer_acc": solved / max(N, 1),
        "step_validity": sum(step_valid) / max(sum(step_total), 1),
    }


def single_step_metrics(model, val_examples, tokenizer, device, max_n=200, bs=64):
    """Teacher-forced single-step: dato il contesto VERO, il modello genera UN chunk.
    Misura reduction-validity (scelta-riduzione) e full-step-validity (anche la copia).
    """
    from ..serialize import check_reduction_only, check_single_step, current_state_from_context
    model.eval()
    items = val_examples[:max_n]
    red = full = tot = 0
    for i in range(0, len(items), bs):
        sub = items[i:i + bs]
        preds = model.realize([c for c, _ in sub], device)
        for (cids, _), p in zip(sub, preds):
            tot += 1
            try:
                prev = current_state_from_context(tokenizer.decode(cids))
            except Exception:
                continue
            chunk = _decode_chunk(p, tokenizer)
            if chunk is None:
                continue
            if check_reduction_only(prev, chunk):
                red += 1
            if check_single_step(prev, chunk)[0]:
                full += 1
    return {"reduction_validity": red / max(tot, 1), "full_step_validity": full / max(tot, 1)}


def dump_samples(model, val_examples, tokenizer, device, k=6):
    """Ritorna k triple (ultima-riga-contesto, chunk VERO, chunk GENERATO)."""
    model.eval()
    items = val_examples[:k]
    preds = model.realize([c for c, _ in items], device)
    out = []
    for (cids, tids), p in zip(items, preds):
        ctx = tokenizer.decode(cids).strip().splitlines()[-1]
        out.append((ctx, tokenizer.decode(tids), _decode_chunk(p, tokenizer)))
    return out


def single_step_edit(model, val_examples, tokenizer, device, mode="site", max_n=400, bs=64):
    """Formato EDIT: dato lo stato corrente, il modello emette UNA riduzione.
    reduction-validity = la riduzione è un sito legale (+ valore corretto se mode='val')."""
    from ..serialize import check_edit, current_state_from_context
    model.eval()
    ok = tot = 0
    for i in range(0, min(len(val_examples), max_n), bs):
        sub = val_examples[i:i + bs]
        preds = model.realize([c for c, _ in sub], device)
        for (cids, _), p in zip(sub, preds):
            tot += 1
            try:
                prev = current_state_from_context(tokenizer.decode(cids))
            except Exception:
                continue
            chunk = _decode_chunk(p, tokenizer)
            if chunk is None:
                continue
            if check_edit(prev, chunk, mode)[0]:
                ok += 1
    return ok / max(tot, 1)


def rollout_edit(model, initial_nodes, answers, tokenizer, device, mode="site", max_steps=16):
    """Rollout sul formato EDIT: il codice applica la riduzione e avanza lo stato."""
    from ..serialize import check_edit
    model.eval()
    N = len(initial_nodes)
    prev = list(initial_nodes)
    alive = [not is_leaf(n) for n in initial_nodes]
    final = [n if is_leaf(n) else None for n in initial_nodes]
    for _ in range(max_steps):
        idx = [i for i in range(N) if alive[i]]
        if not idx:
            break
        ctxs = [tokenizer.encode(render(prev[i]) + " .\n") for i in idx]
        preds = model.realize(ctxs, device)
        for j, i in enumerate(idx):
            ch = _decode_chunk(preds[j], tokenizer)
            if ch is None:
                alive[i] = False
                continue
            ok, ns = check_edit(prev[i], ch, mode)
            if not ok:
                alive[i] = False
                continue
            prev[i] = ns
            if is_leaf(ns):
                final[i] = ns
                alive[i] = False
    solved = sum(1 for i in range(N) if final[i] is not None and final[i] == answers[i])
    return solved / max(N, 1)


def rollout_retry(model, initial_nodes, answers, tokenizer, device, mode="site",
                  max_steps=16, retries=4, temperature=0.7):
    """Rollout NEURO-SIMBOLICO: a ogni passo il modello PROPONE una riduzione
    (campionando), il TOOL (check_edit) VERIFICA; se invalida, RI-PROVA fino a
    `retries` volte. Ritorna l'accuratezza end-to-end (problema intero risolto)."""
    from ..serialize import check_edit
    N = len(initial_nodes)
    prev = list(initial_nodes)
    alive = [not is_leaf(n) for n in initial_nodes]
    final = [n if is_leaf(n) else None for n in initial_nodes]
    for _ in range(max_steps):
        idx = [i for i in range(N) if alive[i]]
        if not idx:
            break
        pending = set(idx)
        applied = {}
        for _attempt in range(retries):
            if not pending:
                break
            cur = list(pending)
            ctxs = [tokenizer.encode(render(prev[i]) + " .\n") for i in cur]
            preds = model.realize(ctxs, device, temperature=temperature)
            for i, p in zip(cur, preds):
                ch = _decode_chunk(p, tokenizer)
                if ch is None:
                    continue
                ok, ns = check_edit(prev[i], ch, mode)
                if ok:
                    applied[i] = ns
                    pending.discard(i)
        for i in idx:
            if i in applied:
                prev[i] = applied[i]
                if is_leaf(prev[i]):
                    final[i] = prev[i]
                    alive[i] = False
            else:
                alive[i] = False
    solved = sum(1 for i in range(N) if final[i] is not None and final[i] == answers[i])
    return solved / max(N, 1)
