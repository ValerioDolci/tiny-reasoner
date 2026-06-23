# UCM-transfer study — il claim del fly casting regge su una NN?

**Origine.** Il paper sulla geometria del fly casting (`flycast_v4/docs/paper2_flycast_geometry.md`)
usa una proiezione UCM (controlled/uncontrolled manifold): si prende un ensemble di
soluzioni near-ottime, si proietta la varianza dei parametri sul Jacobiano di una
variabile-task `V` (1-D "controlled") vs il complemento ortogonale ("uncontrolled"),
e si legge un ratio abundance/precision per-comportamento.

**Domanda del transfer.** Quel tool è riportabile alle reti neurali? La review di Opus
ha mostrato che in alta dimensione il ratio UCM collassa (denominatore costante) e
diventa equivalente alla varianza del comportamento lungo il gradiente — cioè
Fisher-sloppiness / varianza predittiva di Laplace. **L'unica versione che sopravvive**
è un claim PREDITTIVO:

> Una quantità linearizzata calcolata su **UN SOLO checkpoint** predice lo spread
> cross-seed di un comportamento, **senza** dover addestrare l'ensemble.

## Disegno (kill-fast)

Testbed: tiny-reasoner, realizer **AR** (~0.85M, vero Transformer → ha la simmetria di
permutazione che mancava al flycast). Task: riduzione di espressioni prefisse, formato edit.

- **Comportamenti `V_i`** = log-verosimiglianza di validità a uno stato-probe `i`
  (`logsumexp` dei logprob degli edit validi a quello stato). Probe etichettati:
  - **deterministici** (1 sito riducibile → atteso robusto, bassa varianza)
  - **multimodali** (2 siti → knife-edge, alta varianza) — ground-truth di fragilità.
- **Target** (ciò da predire): `Var_seeds(V_i)` su N seed. Misurato in behavior-space
  → nessun allineamento pesi → la simmetria di permutazione NON inquina il target.
- **Predittore** (1 checkpoint): `s_i = ||dV_i/dtheta||^2` (isotropo). Variante Laplace
  diagonale opzionale.
- **Test**: Spearman(`s_i`, `Var_seeds(V_i)`) + sanity: i multimodali hanno Var e `s`
  più alti dei deterministici?

## GO / KILL (criterio Opus)

- **KILL** se `s_i` non batte un baseline banale, o se eguaglia il ranking solo
  avendo già l'ensemble → ridescrizione.
- **GO** se `s_i` su 1 checkpoint predice lo spread multi-seed senza l'ensemble.
  Anche un GO va poi confrontato con churn/Laplace per la novità (rischio subsunzione).

## File
- `common.py` — train AR seed, costruzione probe, readout differenziabile, predittori.
- `smoke.py` — 1 seed, misura tempi, verifica pipeline.
- `run_study.py` — N seed, target+predittore, Spearman, figure. (dopo lo smoke)
