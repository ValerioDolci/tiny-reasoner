# Register-machine study — studio CHIUSO (negativo, non-novel)

Studio esplorativo (2026-06-21/22) attorno all'idea "ragionatore a **stato/contesto bounded**
+ **tool ripiegato in-loop** senza far crescere il contesto". **Esito: il pezzo che cercavamo
(un modello a stato bounded che eguaglia l'attenzione full-context sulla ritenzione, a scala
tiny) NON regge empiricamente.** È riproduzione di risultati noti → niente contributo alla
letteratura. Conservato come record metodologico. Dettagli e log decisionale in `../../NOTES.md`
(voci #31→#44).

## Conclusione in una riga
**L'attenzione (append, contesto pieno O(L²)) regge la ritenzione su stream lunghi (~99% a
L=32); tutti i modelli a stato bounded (SSM diagonale, slot-attention) funzionano a stream
corto (L=8 ~100%) ma crollano a L=32. Il costo del "bounded" è reale a scala tiny.**

## Risultato collaterale UTILE (resta in produzione)
Vettorizzazione dello scan dell'SSM in `tiny_reasoner/model/ssm.py` (loop-su-T → Hillis-Steele):
output identico (err ~1e-7), **backward 3.7× più veloce** (520→139 ms/step), 30/30 test passano.
Validata da `scan_smoke.py` (correttezza) e `scan_bwd.py` (speedup fwd+bwd).

## Mappa script → cosa dimostra
| script | cosa misura | risultato chiave |
|---|---|---|
| `b1_genprobe.py` | generatore B1 (foglie simboliche + tabella esterna mod-97) | risposta uniforme, decorrelata, tool load-bearing |
| `b1_sanity.py` | depth-1 `a op b mod 97`, split train/test | **99.8%** → pipeline/metrica corrette; una singola op modulare si impara |
| `b1_stepwise.py` | B1.0 step-wise + tool (riduzione), risposta finale | **AR 61% greedy / 92% retry** (d2 95/d3 72/d4 15) — il one-shot era a caso |
| `b1_erranalysis.py` | categorie errore SSM per profondità | a d1 (zero selezione) AR 100% vs **SSM 33%**, errori = COPIA cifre → verdetto "SSM fuori" RITIRATO (confound copia) |
| `b1_profile.py` | profilo costi SSM vs AR | SSM train 171s/ep (loop-su-T) = il collo, non il rollout → motiva la vettorizzazione |
| `scan_smoke.py` | correttezza scan parallelo vs loop | errore ~1e-7 |
| `scan_bwd.py` | timing fwd+bwd loop vs parallelo | **3.7×** (il guadagno è nel backward, grafo log2(T) vs T) |
| `srm_genprobe.py` | generatore "macchina a registri STREAMING" + ritenzione | sanity ok + **baseline "ultime-k istruzioni" 99% sbagliato** = serve trattenere |
| `srm_exp1.py` | crossover attn vs ssm per lunghezza (testa classificazione) | attn 99.9→8.7% (L 8→64), ssm scarso ovunque; crollo attn a L≥32 = **undertraining** (recupera a 98.8% con 20k/60ep) |
| `srm_exp2.py` | 3-way attn / ssm / slot-attention (core scambiabile) | @L=32 budget pari: **attn 99.1% · ssm 9.5% · slot 5.5/6.2%**; slot risolve L=8 (99.9%) ma crolla a L=32 |

## Come rieseguire
```
cd <project-root>
venv/bin/python3 experiments/register_machine_study/srm_genprobe.py      # generatore + sanity (no GPU)
QUICK=1 venv/bin/python3 experiments/register_machine_study/srm_exp1.py   # smoke crossover
venv/bin/python3 experiments/register_machine_study/srm_exp2.py           # 3-way (lungo)
```
NB: alcuni script usano `sys.path` assoluto/relativo per importare il package; eseguirli dalla
root del progetto. Erano scratch in `/tmp`, qui storicizzati.

## Se si riprende un giorno
NON ripartire dal toy. Servirebbe un gap reale + benchmark standard (ARC/algorithmic) — vedi
`../../RESUME.md` e `../../BIBLIO.md`. L'idea "tool-fold a contesto bounded" resta plausibile
solo dove l'append esplode davvero (contesti lunghi, scala non-tiny), non qui.
