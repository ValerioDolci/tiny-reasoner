# Piano del Maestro — tiny-reasoner

Pipeline di **insegnamento (guida, NON distillazione)** per addestrare da zero un piccolo
ragionatore. Contesto: vedi `FINDINGS.md` / `NOTES.md` / `RESUME.md`.

## 0. Filosofia
Il maestro NON passa i propri pesi/logit (no distillazione). Dà: **curriculum** calibrato,
**verifica** (checker simbolico = feedback continuo), **hint/scaffolding** (poi sfumati),
e **promuove solo a mastery** raggiunta. Esami sempre su problemi **mai visti**.

## DECISIONE PRESA (Valerio, 2026-06-21): OPZIONE 1 — successo del task
Non studiamo la *coverage* multimodale (su task confluente è academic, zero resa). Obiettivo:
il ragionatore **RISOLVE** affidabilmente delegando ai tool; qualsiasi percorso valido va bene.
Implicazioni (sovrascrivono dove in conflitto):
- **Stadio 2 riformulato**: "selezione di UN passo valido su input più duri" (NON coverage).
  Il collasso su un percorso è accettabile/atteso.
- **Ogni numero in DOPPIO**: GREZZO (no-retry, greedy) + HARNESS (verify+retry). Mai citare
  solo l'harness.
- **Esami = generalizzazione vera**: depth-extrapolation (train ≤k, test >k) + strutture
  mai viste; non split iid.
- **Segnale**: bootstrap supervisionato (stadi 0-1) → **expert-iteration filtrata dal
  verifier** dallo stadio 2 (NON MLE su riduzioni enumerate dall'oracolo = distillazione).
- **Studente**: SSM primario + AR control (oracolo di sanità). Fisso in Sessione 1;
  crescita adattiva = Fase 2 (de-rischiata). Tenere in tasca l'opzione 3 (task non-confluente)
  se in futuro vogliamo che "la scelta del percorso conti".

## 1. Lo studente (architettura) — proposta
- **Primario**: il **ragionatore ricorsivo/SSM a stato fisso** (attention-free, param-efficient,
  allineato alla visione "modello piccolo + tool esterni"). Motivo: è l'architettura di
  interesse E quella di cui *conosciamo la leva* (multimodale ↔ espressività dello stato).
- **Opzionale (fleet)**: stesso curriculum su {AR, recurrent-transformer, SSM} per confrontare
  *quale architettura impara meglio sotto guida* e dove plafona.
- Generazione AR-style (committa), edit-format (output = la decisione, il codice esegue).

## 2. Il syllabus (stadi + ESAME/gate per promuovere)
| stadio | skill | gate (su held-out) |
|---|---|---|
| 0 — La lingua | sintassi + 1 op banale (depth-1, 1 cifra, deterministico) | ≥95% riduzioni valide |
| 1 — Passo obbligato | depth-2, casi a 1 sito: pick+calcolo affidabile | ≥90% sui passi deterministici |
| 2 — Scelta multimodale ⭐ | casi a 2 siti: committarsi a UNO tra più validi | ≥60% validità (qualsiasi valido) |
| 3 — Catena | traccia intera fino alla risposta | final-answer ≥90% col verify+retry |
| 4 — Più duro | depth 3-4 (più siti, catene lunghe) | regge gate 2-3 sul nuovo livello |
| 5 — Tool | operandi da CERCARE (lookup): quando delegare + ripiegare | risolve i problemi-con-lookup |

## 3. Strumenti del maestro
- **Verifier simbolico** = feedback (corretto/sbagliato + *dove*: malformato/sito/valore/copia).
- **Diagnostica per-categoria** → rimedio mirato (sbaglia sito → più multi-sito; sbaglia valore
  → tool calcolatrice prima).
- **Hint sfumati**: presto mostra sito/primo-passo; poi li toglie.
- **Calibrazione (ZPD)** + **interleaving** (quota di vecchi problemi → no catastrophic forgetting).
- NB from-scratch: stadi 0-1 → insegna SOLO via curriculum+verifier (lo studente non "legge"
  ancora il linguaggio); hint linguistici utili dopo.

## 4. Capacità adattiva — il maestro MODIFICA l'architettura quando lo studente plafona
Quando un gate **non passa** dopo budget X, il maestro **diagnostica** *perché* (con la
diagnostica per-categoria) e applica UN intervento mirato (NON NAS cieco):
- plafona sul **multimodale** → ↑ **espressività dello stato** (expand / stato non-diagonale).
  *[la leva che abbiamo MISURATO]*
- non riesce a **comporre** → +1 layer / +R (profondità).
- sbaglia **calcoli** → aggancia il **tool calcolatrice**.
- **warm-start (Net2Net)**: cresce preservando la funzione appresa → non riparte da zero.
**Sequenziamento**: Sessione 1 = studente FISSO + curriculum (provare che l'insegnamento
funziona). Fase 2 = aggiungere la crescita-on-plateau (diagnosis-driven). Evitare di
costruire entrambi insieme (scope-creep).

## 5. REVISIONE Opus (2026-06-21) — revisioni CRITICHE
- ⚠️ **CONFLUENZA → auto-inganno**: il task è confluente (ogni ordine → stessa risposta) →
  collassare su "scegli sempre il primo sito" è OTTIMO per il task. Il gate stadio-2
  (validità) NON rileva il mode-collapse e può premiarlo; verify+retry maschera i cali.
  Rischio: passare i gate e credere di aver insegnato "ragionamento multimodale" avendo
  addestrato una policy collassata. **DECISIONE da prendere**: la *coverage* multimodale è
  un obiettivo (→ metrica distribuzionale entropia/KL sui siti, e NIENTE payoff e2e) oppure
  NO (→ riformulare lo stadio 2 come "selezione di un sito valido su input più duri")?
- **Il nostro "35% multimodale" è VALIDITÀ, non coverage**; e i casi 2-siti sono anche
  stati più GRANDI → "multimodalità" confusa con "difficoltà input". La leva (espressività
  stato) regge; l'etichetta era imprecisa.
- **Metriche da fixare PRIMA del maestro**: (1) coverage distribuzionale come gate-2;
  (2) split GREZZO vs harness (verify+retry) su ogni numero.
- **Studente**: SSM primario + **1 controllo AR** (oracolo di sanità), non fleet intera.
- **Stadi**: gate-2 cumulativo su tutti i precedenti + replay obbligatorio (no forgetting);
  esami rigenerati a ogni promozione; specificare l'asse di generalizzazione (operandi /
  forma-albero / depth-extrapolation), non split iid; inserire stadio 2.5 (catene 2-3 passi)
  prima della catena intera; hint sfumati a ZERO prima dell'esame.
- **Crescita on-plateau**: togliere "aritmetica→calcolatrice" (non-sequitur: nel formato edit
  il codice calcola; errore-valore = copia operandi sbagliata); attenzione **grokking**
  (plateau lungo poi scatto → non amputare); Net2Net NON copre diagonale→non-diagonale
  (smoke-test del warm-start); **+layer, non +R** (R non aiuta, misurato). Control:
  {fixed-small, fixed-big-from-scratch, plateau-grown} — se grown ≤ big, l'adattività è inutile.
- **Segnale**: niente RL. Verifier-reward NON bootstrappa da zero (init = garbage). →
  **bootstrap supervisionato (0-1) + expert-iteration filtrata dal verifier (da stadio 2)**.
  ⚠️ MLE su riduzioni enumerate dall'oracolo = **distillazione dell'oracolo** (tradisce
  "guida non distillazione"); la versione fedele è bootstrap minimo + self-generation.
- **Reco Opus #1**: fixare il righello (coverage + grezzo/harness) e prendere la DECISIONE
  confluenza PRIMA di costruire qualsiasi maestro.
