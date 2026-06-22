# tiny-reasoner — Punto di sosta & ripresa

> **⛔ PROGETTO CHIUSO (2026-06-22) — studio negativo, non-novel.** L'idea "stato/contesto
> bounded + tool-fold in-loop che eguaglia l'attenzione full-context" non regge a scala tiny
> (i modelli bounded crollano sulla ritenzione oltre stream corti; l'attenzione no). Riproduzione
> di risultati noti → niente paper. Record completo in `experiments/register_machine_study/`
> (+ README) e `NOTES.md` #31→#44. Resta utile: scan SSM vettorizzato in `ssm.py` (3.7×).
> Il testo sotto è lo stato PRE-chiusura (la direzione "ricorsivo a stato fisso + tool in-loop"
> è quella poi testata e non confermata empiricamente).

Milestone dopo 9 step esplorativi. Per i dettagli: `FINDINGS.md` (sintesi) e `NOTES.md`
(log completo). Git: ogni step è un commit; esperimenti in `experiments/step*`.

## Dove siamo (consolidato)
Risultati solidi e *trasferibili*:
- **Rappresentazione/formato domina** (il confound della copia nascondeva tutto).
- **Sequenziale/coordinato > parallelo-cieco** sulla multimodalità (one-shot 29% vs AR/diffusion ~60-68%).
- **Neuro-simbolico = affidabilità**: modello propone + tool calcola/verifica + retry → ~94% end-to-end, 100% sui calcoli.
- **Scaling non è la leva** sul task pulito (6× params → +7pt).
- **Latent reasoning è difficile**: continuo fragile / VQ discreto non generalizza; non batte il discreto+tool.
- **Recurrent-depth**: iterare aiuta (di più sui casi duri) ma NON estrapola in setup naive (serve training R-randomizzato, vedi Huginn).

## Meta-conclusione (onesta)
Gran parte è **riproduzione di letteratura nota** su un **toy custom** (non benchmark
standard). Ottimo come didattica; **non è nuovo**. Per "utile + NUOVO" serve: (1) trovare
un gap reale con lit-review mirata, (2) usare un setup comparabile, (3) costruire mirati.

## ⭐ DIREZIONE PRINCIPALE (idea Valerio, 2026-06-21) — "ricorsivo a stato fisso + tool in-loop"
Un ragionatore con **working-memory di dimensione FISSA** che ci itera sopra (recurrent),
e a ogni iterazione può **chiamare un tool, RIPIEGARE la risposta DENTRO lo stato fisso
(non appenderla al contesto) e continuare a iterare**, fino all'output — **senza far
crescere il contesto**.
- **Vantaggio chiave**: disaccoppia profondità-ragionamento (R iterazioni, lineare) da
  dimensione-contesto (n fisso) → attenzione O(n²) bounded comunque pensi; RAM bounded.
  Risolve il quadratico che il nostro ricorsivo attuale NON risolve (itera lo stesso
  contesto = R×O(n²)).
- **Pezzi esistenti**: looped/recurrent (Universal Transformer/Huginn/Ouro), memoria fissa
  (NTM/DNC, Recurrent Memory Transformer), tool-use (Toolformer/ReAct — ma APPENDONO al
  contesto → cresce). La SINTESI (stato fisso + tool ripiegati in-place + zero crescita)
  non è standard/nominata → candidato NUOVO plausibile (da confermare con lit-review).
- **Nodo cruciale**: lo stato fisso è un collo di bottiglia (perdita di info, tensione
  RNN-vs-transformer). Funziona a working-memory bounded (aritmetica/algoritmi/multi-hop
  corti), fatica su long-range. DOVE sta il punto di pareggio = domanda empirica.
- **Ripresa**: lit-review su questo synthesis → se gap, benchmark standard + costruire.
- **Arricchimenti (idee Valerio, 2026-06-21 sera)**:
  - **Buffer fisso a 2 regioni**: `core` piccolo persistente + `scratch` grande transitorio
    (spazio per pensare + I/O tool). Ogni iterazione R: espandi nello scratch + chiama tool →
    condensa nel core → azzera scratch → R+1. Bounded, no quadratico, tool-in-loop.
    Lit: NTM/DNC + Recurrent Memory Transformer (core=memory tokens) + twist nuovo (tool-in-scratch).
  - **Scratch LATENTE** (pensa non in linguaggio umano, à la Coconut) → più espressivo;
    trade-off: perdi audit intermedio (resta su core decodificabile + I/O tool discreti).
  - **Maestro-AI che GUIDA, non distilla**: curriculum + feedback + hint + verifica.
    INSIGHT: un ragionatore latente NON si può distillare (rappresentazione diversa) → si
    DEVE insegnare da fuori (come un maestro che non legge la mente). (a)+(b) si rinforzano.
    Proto-maestro già presente = verificatore simbolico. Lit: curriculum learning, process
    supervision, LLM-as-teacher. Nodo: credit-assignment "feedback-umano → processo-latente"
    (probabile RL/curriculum). Task per testare: riduzione con operandi da CERCARE (tool lookup).
- ✅ **LIT-REVIEW FATTA** (vedi `BIBLIO.md`): architettura GIÀ tracciata (SSM/Mamba =
  stato fisso lineare; Huginn = recurrent-depth; Coconut/compression = condensazione;
  "Thinking States" 2602.08332 = contesto statico; "Tiny Recursive Reasoning with Mamba-2"
  2602.12078 su ARC = ~80% l'idea, manca SOLO il tool). **GAP CONFERMATO**: il survey
  2507.06203 elenca come problema APERTO il "tool nel loop latente senza appendere al
  contesto" = il nostro pezzo. **Target**: tiny recursive SSM reasoner + tool-folding
  in-loop, su ARC/algorithmic. Ripresa: leggere a fondo 2602.12078 + 2507.06203 §tool,
  poi prototipare il tool-folding.

## Altre direzioni candidate
1. **Allocazione di compute "pensa-vs-delega"** [reco]: piccolo ragionatore che IMPARA ad
   allocare tra {iterare di più (think), chiamare calcolatrice, chiamare lookup-conoscenza}
   + verificatore. = la visione originale (modello piccolo che ragiona + sistemi esterni).
   Angolo plausibilmente meno battuto: allocazione APPRESA think-vs-delegate a scala tiny
   from-scratch. **DA CONFERMARE che è un gap (lit-review).**
2. **Diagnostico-multimodalità**: la metrica "validità per n. siti validi" come lente per
   valutare i generatori sul "scegliere tra step equivalenti". Probe/benchmark piccolo.
3. **RAG tiny-from-scratch**: modello piccolo che impara a interrogare conoscenza esterna
   (novità marginale, RAG è enorme — salvo angolo scala-tiny).

## Prossimo passo concreto alla ripresa
1. **Lit-review focalizzata** sulla direzione scelta → confermare il GAP (non ri-riprodurre).
2. Se gap confermato → adottare un **benchmark standard piccolo** (Countdown / ListOps /
   algorithmic) per essere comparabili.
3. Costruire mirati al contributo.

## Open questions
- "Think-vs-delegate allocation appresa" è davvero un gap? (lit-check: Toolformer, ACT,
  PonderNet, router/MoE-of-tools, verifier-guided — capire cosa NON copre)
- Quale benchmark standard adottare per essere comparabili?
- (R-extrapolation con training R-randomizzato à la Huginn: probabilmente non vale, è noto.)

## Come riprendere
Leggi `FINDINGS.md` + questo file. git tag `milestone-exploration-v1`. Riparti dalla
lit-review della direzione scelta, NON da nuovi esperimenti sul toy.
