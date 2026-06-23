# Risultati — UCM-transfer study (16 seed, AR ~0.80M)

**Data**: 2026-06-23 · 16 seed × 80 probe (40 det, 40 multi) · 806s wall.

## Numeri

Target = `Var_seeds(V_i)` (spread cross-seed della log-verosimiglianza di validità).

| Predittore | ALL | MULTI-only | DET-only | per-seed median |
|---|---:|---:|---:|---:|
| `s_i = ‖∂V/∂θ‖²` (gradiente, 1 ckpt) | 0.924 | 0.845 | 0.588 | 0.919 |
| `‖V_i‖` confidenza (1 forward, 1 ckpt) | 0.926 | 0.855 | 0.576 | 0.923 |
| `mean-V` (usa l'ensemble) | 0.991 | 0.983 | — | — |
| etichetta `n_sites` (det/multi) | 0.735 | — | — | — |

(Spearman; valori da `study_results.json` + baseline single-checkpoint da `matrices.npz`.)

## Verdetto: KILL (ridescrizione)

1. **Il fenomeno è reale**: una quantità su UN solo checkpoint predice lo spread
   cross-seed (~0.92, robusto su tutti i seed). La parte "predittiva senza ensemble"
   del criterio GO di Opus è soddisfatta.
2. **Ma l'apparato UCM/gradiente NON aggiunge nulla**: la semplice **confidenza del
   modello** `‖V_i‖` (un forward pass, niente backprop) eguaglia `s_i` ovunque
   (0.926 vs 0.924 ALL; 0.855 vs 0.845 MULTI). La proiezione `∂V/∂θ` non compra niente
   che una lettura banale di quanto il modello è sicuro non dia già.
3. Conferma empirica (su un vero Transformer, con simmetria di permutazione) della
   previsione di Opus e dell'algebra: in alta-D il ratio abundance collassa sulla
   varianza-di-comportamento = incertezza predittiva, **misurabile direttamente**.

## Caveat (devil's advocate su noi stessi)
Task giocattolo con un solo asse di difficoltà dominante (det vs multi). Su un task con
più assi comportamentali indipendenti — dove confidenza e varianza cross-seed si
disaccoppiano — la storia potrebbe cambiare. Ma su questa evidenza non c'è alcun segnale
che il macchinario gradiente/UCM porti valore oltre la confidenza. Non si pesca.

**Conclusione**: il tool UCM del fly casting **non si trasferisce** come analisi NN con
valore aggiunto — si riduce a incertezza/confidenza nota. Studio chiuso negativo.
