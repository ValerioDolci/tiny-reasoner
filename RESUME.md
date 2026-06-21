# tiny-reasoner — Punto di sosta & ripresa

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

## Obiettivo ripresa: utile + nuovo — direzioni candidate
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
