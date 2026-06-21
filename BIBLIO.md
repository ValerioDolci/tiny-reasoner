# Lit-review: "ragionatore a stato fisso condensato + tool in-loop" (idea Valerio)

Rassegna mirata (2026-06-21) per capire se la direzione è tracciata e dove sta il gap.

## VERDETTO IN UNA RIGA
La parte **architettura del ragionamento** (stato fisso condensato + iterazione + niente
attenzione quadratica) è **largamente tracciata e in piena convergenza 2025-26**. Il pezzo
**tua possibile novità** — *ripiegare le chiamate-tool DENTRO lo stato ricorsivo senza far
crescere il contesto* — è un **gap esplicitamente identificato** da un survey 2025.

---

## 1. La strada È tracciata (la tua intuizione = la frontiera 2025-26)

### a) "Niente attenzione quadratica / stato fisso" → State Space Models
- **Mamba / Mamba-2** (Gu & Dao 2023, arxiv 2312.00752): SSM *selettivo*, tempo LINEARE,
  **stato ricorsivo di dimensione FISSA** che impara a tenere l'info rilevante e scartare
  il resto. = esattamente il tuo "condensa il contesto alle info necessarie, niente n²".
- Parenti: **RWKV-6, RetNet, GLA, HGRN-2, DeltaNet** (stato matriciale aggiornato a
  decay-and-refresh; DeltaNet = update come gradient-descent online = "raffina iterando").

### b) "Iterare lo stesso modello per pensare di più" → recurrent-depth / looped
- **Universal Transformer + ACT** (Dehghani 2018), **Huginn** ("Scaling Test-Time Compute
  with Latent Reasoning: Recurrent Depth", arxiv 2502.05171, NeurIPS'25 spotlight) — itera
  un blocco a profondità arbitraria a test-time, KV-cache sharing, compute adattivo per-token.
- **Ouro, CoTFormer, AlgoFormer, Recursive Transformer** (struttura Prelude/Loop/Coda).

### c) "Condensare il contesto alle info necessarie, continuamente strutturato"
- **Gist tokens** (condensa il prefisso in pochi token virtuali), **Recurrent Context
  Compression** (32× compressione), **AutoCompressors** (token di compressione che poolano
  l'info saliente e condizionano i segmenti successivi). **Coconut** (rifeed dell'hidden
  state come "pensiero continuo"), **CCOT / VQ-VAE** (comprime il ragionamento in token latenti).

### d) "Stato fisso, contesto che NON cresce" → quasi la tua idea, letterale
- **"Latent Reasoning with Supervised Thinking States"** (arxiv 2602.08332): mantiene una
  **dimensione di contesto STATICA**, inietta lo *stato compresso* nelle rappresentazioni
  future a uno strato basso → condiziona sul ragionamento **SENZA estendere il contesto**.

### e) "Tiny + ricorsivo + SSM su PURO ragionamento" → ~80% la tua idea
- **"Tiny Recursive Reasoning with Mamba-2 Attention Hybrid"** (arxiv 2602.12078): ibrido
  Mamba-2 (SSM) + attenzione selettiva, **stato fisso ricorsivo**, modelli TINY, su **ARC**
  (Abstraction & Reasoning Corpus = puro pensiero, non coding/letteratura!). Manca SOLO il tool.

### f) La mappa completa
- **"A Survey on Latent Reasoning"** (arxiv 2507.06203): tassonomia **ricorsione verticale**
  (iterare gli stessi layer = profondità) vs **orizzontale** (evolvere uno stato compresso =
  la tua condensazione). La tua idea sta a cavallo delle due.

---

## 2. IL GAP — la tua possibile novità (esplicitamente aperto)
Il survey (2507.06203), tra i problemi aperti, dice **testualmente**:
> "Nessun framework collega i loop di latent reasoning a tool esterni / azioni strutturate
> **senza appendere al contesto / senza rompere l'astrazione ricorrente**."

= **esattamente** il tuo pezzo: *chiama il tool, RIPIEGA la risposta DENTRO lo stato
ricorsivo, continua a iterare, zero crescita di contesto.* Tutti i tool-use attuali
(Toolformer/ReAct) **appendono** al contesto → torna il quadratico. La fusione tool↔stato-fisso
è territorio aperto.

## 3. Benchmark giusti ("pensiero, non coding/letteratura")
- **ARC / ARC-AGI** (ragionamento astratto puro — usato dal Tiny-Recursive-Mamba).
- Algorithmic reasoning: **CLRS-30**, ListOps, parity/addition, **Countdown**, Sudoku.

## 4. GitHub / repo
- `state-spaces/mamba` (Mamba ufficiale) · `BlinkDL/RWKV-LM` · Awesome-state-space-models
  (radarFudan) · Awesome-Mamba-Collection (XiudingCai)
- Awesome-LLM-Compression (HuangOwen) · `scottfalconer/compact-memory` (context compression)
- Huginn (recurrent-depth) · Coconut (wassname/coconut) · dLLM (ZHZisZZ/dllm)

---

## CONCLUSIONE + piano ripresa
- **La tua intuizione è azzeccata**: sei arrivato in autonomia esattamente sulla frontiera
  2025-26 (SSM + recurrent-depth + condensazione). Validante, ma NON virgin territory.
- **Il pezzo nuovo plausibile**: **tool-in-loop ripiegato nello stato ricorsivo senza
  crescita di contesto** — gap *esplicitamente* identificato dal survey.
- **Target "utile + nuovo"**: un **tiny recursive SSM reasoner** (à la Tiny-Recursive-Mamba)
  + il **meccanismo NUOVO di tool-folding in-loop**, su **ARC / algorithmic**.
- **Prossimo passo ripresa**: leggere a fondo Tiny-Recursive-Mamba (2602.12078) + il survey
  (2507.06203) §tool, poi prototipare il tool-folding su un task algoritmico piccolo.
