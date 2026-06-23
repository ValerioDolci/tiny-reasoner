# Tiny-Reasoner — micro-lab di ragionamento

## Cos'è
Progetto esplorativo (gioco + ricerca) per costruire **da zero** modellini di
ragionamento piccoli (1–50M params) su Mac M4 e testare ipotesi architetturali.
Focus distintivo (idea Valerio): **core ricorsivo + moduli specialistici
congelati, chiamabili dal latent space**. Design log completo in `NOTES.md`.

## Regole specifiche (oltre a quelle globali in ../CLAUDE.md)
- **Niente codice senza accordo esplicito di Valerio.** Si progetta e si ragiona
  PRIMA. Stato attuale: fase di design.
- **Anti scope-creep**: un micro-mondo, una metrica, una ipotesi per volta.
  Ogni esperimento deve produrre un grafico che dice qualcosa.
- **Dati**: generatore procedurale per la ground-truth (verità a terra al 100%,
  dati infiniti, zero contaminazione). LLM solo per la superficie linguistica.
- **Locale** (Regola 9). Venv: `python3`.
- **Appunti sempre aggiornati** in `NOTES.md` a ogni decisione/esperimento.

## Stato corrente
- **2026-06-23 — side-study UCM-transfer (autorizzato da Valerio), CHIUSO NEGATIVO.**
  Domanda: il tool UCM (controlled/uncontrolled manifold) del paper fly-casting
  (`flycast_v4/docs/paper2_flycast_geometry.md`) si trasferisce all'analisi di NN? Pre-check:
  lit search (UCM non applicato a pesi NN; ma backbone = Fisher-sloppiness, già mainstream) +
  review Opus (in alta-D il ratio abundance collassa sulla varianza-di-comportamento = Laplace;
  l'unica versione che sopravvive è un claim PREDITTIVO single-checkpoint, gated da 1 esperimento
  kill-fast). Esperimento in `experiments/ucm_transfer_study/` (AR 0.80M, 16 seed × 80 probe,
  806s): il predittore `s=‖∂V/∂θ‖²` predice `Var_seeds(V)` (~0.92, robusto) **MA non batte la
  banale confidenza `‖V‖` di un forward pass** (0.924 vs 0.926 ALL; 0.845 vs 0.855 MULTI).
  **Verdetto KILL = ridescrizione**: l'UCM è uno strumento *dimensionale* (richiede sottospazi
  comparabili come le 16-D del flycast); in una NN il null-space ~800k-D fa annegare
  l'informazione direzionale → resta solo "difficoltà per-esempio", che la confidenza dà già.
  Unico transfer onesto residuo: finding rtol "posizione robusta/curvatura fragile" ↔
  sharpness sensibile a precisione numerica. Record: `experiments/ucm_transfer_study/RESULTS.md`.
- **2026-06-22 — PROGETTO CHIUSO (studio negativo, non-novel).** Decisione di Valerio:
  ci si ferma, non è un contributo alla letteratura. Esito: l'idea "modello a stato/contesto
  bounded + tool-fold in-loop che eguaglia l'attenzione full-context" **non regge a scala tiny**
  (l'attenzione regge la ritenzione su stream lunghi, i modelli bounded crollano oltre L~8-16).
  È riproduzione di risultati noti. **Resta utile**: la vettorizzazione dello scan SSM in
  `tiny_reasoner/model/ssm.py` (3.7× backward, 30/30 test). Record completo dello studio in
  `experiments/register_machine_study/` (+ README) e log decisionale in `NOTES.md` (#31→#44).
  Se si riprende: NON dal toy — serve gap reale + benchmark standard (vedi `RESUME.md`/`BIBLIO.md`).
- *(storico)* 2026-06-21: cartella creata, fase DESIGN. Poi: ridefinizione task con Opus →
  macchina a registri → studio empirico → chiusura.
