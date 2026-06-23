# Tiny-Reasoner — Lab Notebook

> Micro-laboratorio per costruire da zero un modellino di ragionamento e testare
> ipotesi architetturali. Per gioco e ricerca, tutto in locale su Mac M4.
> Append-friendly: ogni sessione aggiunge in fondo a "Log".

---

## Principi guida
- **Un micro-mondo, una metrica, una ipotesi alla volta** (anti scope-creep).
- **Generatore procedurale** per la verità a terra; **LLM solo per la superficie**
  linguistica (parafrasi, distrattori, varietà). Mai far definire all'LLM cosa è
  corretto.
- Modelli **1–50M params**, iterazione in minuti–ore (MLX o nanoGPT + PyTorch MPS).
- Ogni esperimento = un grafico che dice qualcosa. Cambiare **una sola variabile**
  per volta.

---

## Visione architetturale (idea Valerio, 2026-06-21)
Mix di due ingredienti:

### 1. Core ricorsivo / ricorrente
Un blocco che **cicla N volte in latent space** (weight-tying across depth).
Razionale: massima potenza per parametro, plausibilità biologica (ricorrenza
corticale, loop talamo-corticali). È il candidato principale per "condensare il
ragionamento" (vedi filo discussione precedente: il diffusion NON aiuta il
reasoning, il latent/recurrent reasoning sì).

### 2. Moduli "nodo" pre-addestrati e CONGELATI
Coprocessori specialistici (calcolatrice, buffer/memoria, router di tool nel
latent space) che **NON vengono toccati** dal training del core. Il core deve
**imparare a chiamarli**.

### Mappatura sul prior art (stiamo sulle spalle di giganti)
- **Core ricorsivo** → Universal Transformer (Dehghani 2018), Adaptive
  Computation Time (Graves 2016), Recurrent-Depth Latent Reasoning (Geiping
  2025), Coconut / Chain-of-Continuous-Thought (Meta 2024).
- **Buffer / memoria** → Neural Turing Machine + Differentiable Neural Computer
  (Graves 2014/2016). Il "buffer" di Valerio = memoria esterna read/write
  differenziabile.
- **Imparare a chiamare moduli** → Toolformer (Schick 2023), ma a livello di
  TESTO. La novità della proposta è la chiamata in **LATENT SPACE**.
- **Adapter latente core→modulo congelato** → stesso pattern dei *projector*
  multimodali (frozen encoder + projector trainato): "Frozen" (Tsimpoukelli 2021),
  proiezione stile LLaVA.
- **Moduli composabili** → Neural Module Networks (Andreas 2016); MoE (ma MoE è
  co-addestrato, non congelato — differenza chiave).

### IL NODO CRUCIALE: l'interfaccia (qui la ricerca vive o muore)
Come fa il core a (a) **decidere** di chiamare un modulo, (b) **impacchettare**
gli argomenti nel "linguaggio latente" del modulo, (c) **rileggere** il risultato?

Due regimi:
- **Soft / differenziabile**: il core emette un vettore latente, il modulo è una
  funzione differenziabile, il gradiente PASSA attraverso il modulo congelato
  (pesi fermi, ma il gradiente allena l'*adapter* del core).
  - Pro: end-to-end, training stabile. Contro: serve modulo differenziabile; il
    core deve imparare il formato d'ingresso del modulo.
- **Discreto**: il core decide "chiama calcolatrice(a, b, +)". Decisione non
  differenziabile → RL / Gumbel-softmax / straight-through.
  - Pro: realistico, il modulo può essere black-box (anche una funzione Python).
    Contro: credit assignment difficile (reward sparso).

**Strategia consigliata**: partire **SOFT** per imparare il meccanismo
dell'interfaccia, poi graduare a discreto.

**Tiering dei tool** (conferma Valerio, 2026-06-21): tool *basilari* (calcolatrice,
buffer) → chiamata e **ritorno entrambi in latent** (soft, differenziabile). Tool
*macro* esterni (web, code-exec) → chiamata testuale/discreta. Due livelli distinti.

### Tensione da nominare onestamente
Una "calcolatrice congelata perfetta" e una "funzione Python chiamata come tool"
sono quasi la stessa cosa funzionalmente. La domanda scientifica non banale è:

> Un core ricorsivo può imparare a USARE un coprocessore neurale congelato via
> interfaccia latente in modo più **sample-efficient / composizionale** che
> imparare la skill da solo?

Inquadrare SEMPRE l'esperimento così, altrimenti si reinventa il tool-calling.

Perché congelare ha senso:
- **Garanzia** di correttezza (il modulo non si degrada col gradiente).
- **Composabilità / riuso** (una libreria di competenze pre-addestrate).
- **Studio pulito**: separi "saper chiamare" da "saper fare".

### 3. Generazione gerarchica: sequenziale-tra-chunk, diffusion-dentro-chunk (idea Valerio, 2026-06-21 #2)
**Idea**: non pensare token-per-token. Pensa **sequenzialmente a livello di unità
semantiche** (frase / "pensiero"), e **dentro** ogni unità genera in parallelo con
un passo diffusion. Cioè: **AR (sequenziale) TRA i chunk, diffusion (parallelo)
DENTRO il chunk**.

**Perché è la sintesi giusta, non un hack**: risolve esattamente il "Flexibility
Trap" (vedi turno precedente). Il ragionamento ha ordine causale TRA le idee, ma
DENTRO una singola frase l'ordine conta meno. Tieni la spina dorsale sequenziale
dove il reasoning ne ha bisogno (tra i pensieri) e prendi la velocità del diffusion
dove l'ordine è poco importante (dentro il pensiero).

**Esiste già, con due nomi precisi**:
- **Block Diffusion / BD3-LM** (Arriola et al., ICLR 2025 Oral): AR sui *blocchi*,
  diffusion *dentro* il blocco. La dimensione del blocco è la manopola che
  interpola AR↔diffusion. Follow-up 2026: "Diffusion-in-Diffusion" (2601.13599),
  "Esoteric LMs" (2506.01928), "DiRL". **Dato chiave**: un BD3-LM con ~1.4B params
  attivi regge il confronto con Qwen2.5-3B su knowledge/coding/reasoning →
  l'ibrido è *parameter-efficient*, esattamente la nostra tesi di fondo.
- **Large Concept Models / LCM** (Meta, Dic 2024): AR a livello di **frase**
  (predice il prossimo "concetto" in uno spazio di embedding di frasi, SONAR), con
  un **decoder diffusion** che realizza il concetto in token (One-Tower /
  Two-Tower diffusion LCM). Follow-up 2026: "Dynamic LCM — Latent Reasoning in an
  Adaptive Semantic Space" (2512.24617). È *letteralmente* il "pensa
  sequenzialmente a frasi".

**L'insight che unifica tutto**: è lo **STESSO scheletro** del tool-call in latent.
Un **core ricorsivo/sequenziale** emette una *direttiva latente* (un
"concetto"/"piano"); un **realizzatore specializzato** la trasforma in output
concreto e la rimanda come latente. Il realizzatore può essere un **modulo
congelato** (calcolatrice, buffer) OPPURE un **decoder diffusion** che realizza il
chunk. Quindi le due idee di Valerio NON sono due architetture: sono la stessa.
> `core ricorsivo → direttiva latente → realizzatore → risultato latente`

**Dove serve cautela (onesto)**:
1. **Granularità = manopola critica.** Più grosso il chunk diffuso, più il
   Flexibility Trap rientra *dentro* il chunk (un paragrafo HA ordine logico
   interno). Sweet spot plausibile: **frase / span sotto-frase**, non paragrafo.
2. **Lo spazio degli embedding è il punto duro.** LCM ha dovuto usare uno spazio
   pre-addestrato (SONAR) e ha scelto il diffusion *proprio perché* la regressione
   MSE collassa sulla media. Predire in latente continuo è finicky.
3. **Budget di complessità.** Diffusion-from-scratch + chunking + condizionamento
   gerarchico = molti più pezzi mobili di un nanoGPT-AR → attenzione allo
   scope-creep.

**De-risk (proposta)**: poiché è lo stesso scheletro, **non si sceglie**.
1. Prima il **core ricorsivo + interfaccia a direttive latenti** (serve comunque).
2. Realizzatore di chunk **non-diffusion** all'inizio (decoder AR o predittore
   parallelo one-shot) per validare l'ipotesi "ragionare a livello di frase".
3. Solo dopo si **sostituisce** il realizzatore con un vero passo diffusion.
Così partiamo "da una cosa del genere" (lo scheletro gerarchico) senza far
esplodere tutte le incognite insieme.

#### Chunk boundary: fisso ora, appreso dopo (punto 1, Valerio)
Si PUÒ lasciar decidere al modello quando chiudere un chunk. Meccanismo pulito: un
token **EOC** (end-of-chunk) / predittore di lunghezza dentro il blocco — "chiudere
il chunk" = "predire EOC", esattamente come funziona EOS nel processo AR-tra-blocchi.
Costo: interagisce con la generazione parallela dentro il blocco (blocco a lunghezza
max + padding + EOC). **Strategia**: partire con boundary **fissi/marcati dai dati**
(isolare la meccanica diffusion), poi **sbloccare** l'EOC appreso. Una incognita
per volta.

**Affinamento (Valerio): l'EOC = il punto `.`** Il modello decide la lunghezza del
chunk decidendo *dove mettere il punto* — quando mette `.`, la frase è chiusa.
Pulito perché il `.` è un token reale nei dati → boundary **supervisionato gratis**.
Caveat: in testo libero il `.` è ambiguo (decimali `3.14`, abbreviazioni `ecc.`) →
servirebbe un segmentatore; in un dominio **controllato** (toy) è netto e lo
controlliamo noi.

#### Perché il latente continuo è duro (punto 2, spiegazione)
Se alleni un modello a predire il **vettore** del prossimo concetto con loss MSE, e
ci sono molte continuazioni valide, la predizione ottima in MSE è la **media** di
tutti i vettori validi → un punto sfocato che decodifica in spazzatura
(*regression-to-the-mean* / mode averaging). Il **diffusion risolve** perché modella
l'intera **distribuzione** e ne **campiona una moda** (una continuazione specifica),
invece di mediare. Ecco perché LCM (a) usa il diffusion e (b) si appoggia a uno
spazio di embedding pre-addestrato (SONAR): predire vettori richiede uno spazio ben
strutturato e decodificabile.
→ **Conseguenza pratica per noi**: nel toy si lavora con **token discreti**
(block/discrete diffusion, stile BD3-LM) → **nessuno spazio di embedding da
costruire**, e la regression-to-mean **sparisce**. Il concept-level continuo (LCM)
si tiene per molto dopo.

#### Affinamento Valerio (2026-06-21 #4): la multimodalità è una proprietà del TASK
Osservazione: uno **strumento di logica** non completa frasi libere, *segue
ragionamenti* → dato lo stato, il passo successivo è (quasi) **determinato**.
**È corretto, ed è un punto importante**: la regression-to-mean nasce dal *mediare
su molti target validi*; se il prossimo passo è **unico**, non c'è nulla da mediare
→ MSE/predizione semplice va benissimo e **il diffusion non serve**. La
multimodalità è proprietà del **task**, non della predizione in latente. Lingua
aperta = multimodale; ragionamento deterministico = no.
**Conseguenze (principio di design)**:
- Abbinare il **generatore all'entropia del target**: target a bassa entropia
  (passo logico deterministico) → predittore semplice; target ad alta entropia
  (superficie linguistica, o **ricerca/branching** con più mosse valide) → lì il
  diffusion paga (campiona una moda; cfr. "Diffuse Thinking").
- → Rinforza il Track B: i **moduli deterministici congelati** sono esattamente i
  realizzatori a bassa entropia.
**Due caveat onesti**:
1. **Ordine canonico**: lo stesso problema ha spesso più *ordini di passi* validi
   (`(3+4)*(2+5)`: prima `3+4` o `2+5`?) → multimodalità che rientra. Va **imposto
   un ordine canonico** nei dati (es. left-to-right) per restare deterministici.
2. **Ragionamento con ricerca/branching** (prove, pianificazione) resta
   multimodale per natura — lì il diffusion torna utile.
**Esperimento che lo MISURA**: stesso task in due condizioni →
(1) passi pienamente deterministici (ordine canonico, superficie fissa) → predittore
   semplice basta, diffusion senza vantaggio (conferma l'intuizione di Valerio);
(2) iniettare multimodalità (superficie variata: `7*2=14` vs "due volte 7 fa 14", o
   libertà d'ordine) → MSE sfoca, diffusion recupera.
Così il punto 2 diventa un grafico.

---

## Decisione di scoping (Valerio, 2026-06-21)
- **Track A (ORA)**: testare un **diffusion sequenziale** (block/discrete) su un
  task **semplice** → capire come funziona e come farlo funzionare bene.
- **Track B (DOPO, separato)**: **tool-calling nel latente** — filone a sé, da
  integrare poi sullo stesso scheletro.
- Ora si RAGIONA; costruzione e scelta "monolite vs pezzi" più avanti.

## Su cosa addestrare il Track A (questione dirimente)
**Raccomandazione: tracce algoritmiche a step (es. aritmetica multi-step).**
Esempio: `3+4=7 ; 7*2=14 ; 14-5=9`. Ogni step = un **chunk**.
Perché è il task ideale per PARTIRE:
- **Struttura giusta**: dipendenza causale TRA i chunk (step N+1 usa il risultato
  di N) = dove serve la spina AR; DENTRO il chunk è corto e parallelizzabile = casa
  del diffusion. Testa esattamente l'ipotesi dell'architettura.
- **Ground truth esatta**, dati infiniti, **metrica di length-generalization**
  (accuratezza vs numero di step) → si vede davvero "funziona bene".
- **Vocab minuscolo** (cifre, operatori, separatori), char-level, sequenze corte →
  training in **minuti** su M4.
- **Evita** il problema del latente continuo (token discreti).
- Aggancio naturale al **boundary appreso**: il `;` è l'EOC → prima dato, poi
  predetto.
**Come**: discrete/masked diffusion (absorbing-state, stile D3PM / MDLM / BD3-LM)
sui blocchi-step, AR tra i blocchi. Versione ancora più semplice per cominciare:
realizzatore di blocco **masked-parallel one-shot** (non-diffusion), poi upgrade a
diffusion iterativa vera → si impara l'harness prima della complessità delle noise
schedule.
**Alternativa** (scartata come primo task): testo libero stile TinyStories →
metrica fuzzy, struttura a chunk meno netta. Buono come secondo task.

---

## Task design — Track A v0 (deciso 2026-06-21): riduzione di espressioni, ORDINE LIBERO
Valerio: **non** fissare l'ordine dei passi → multimodalità voluta → il diffusion
ha un lavoro. Task: **valutazione di espressioni aritmetiche per riduzioni
successive**, con ordine di riduzione **libero**.

**Esempio (una delle tante tracce valide)**:
`((3+4)*2)+(5*6)` →
`3+4=7. ((7)*2)+(5*6). 5*6=30. (7*2)+(30). 7*2=14. 14+30. 14+30=44.`
Un'altra traccia valida riduce prima `5*6` → **più passi-successivi validi allo
stesso stato**.

**Perché il diffusion conta — versione PRECISA per token discreti**: a ogni stato
ci sono più riduzioni valide → la distribuzione del **prossimo chunk** è multimodale
(`3+4=7.` OPPURE `5*6=30.`). Un realizzatore **one-shot masked-parallel** predice le
posizioni in modo ~indipendente → **mescola le mode** e produce passi-frankenstein
invalidi (es. `3*6=30`). È l'**analogo discreto della regression-to-mean** (il
"multimodality problem" della generazione non-autoregressiva, NAT). Il **diffusion
lo risolve** col raffinamento **iterativo** (più passaggi, ogni token vede gli altri
già riempiti) → si **impegna su una moda coerente**, mantenendo il parallelismo.
**Questo È il punto dell'esperimento.**

**Ladder (ora con senso scientifico, non solo "più facile prima")**:
- baseline che DEVE fallire sulla multimodalità: realizzatore one-shot
  masked-parallel → attesi step invalidi (mode-blending);
- upgrade: realizzatore **diffusion iterativo** → attesi step validi a parità di
  parallelismo. La differenza = il valore del diffusion, misurato;
- (riferimento alto: AR token-by-token gestisce le mode ma è sequenziale/lento.)

**Generatore (Python, da costruire al via)**:
- espressioni random (manopole: profondità, range numeri, operatori +/*/−);
- funzione che **enumera tutte le riduzioni valide** da uno stato (check di validità
  del passo) e calcola il **valore finale** (ground truth);
- tracce di training con ordine di riduzione **casuale** (espone la multimodalità).

**Vocab** (char-level, ~20 token): `0-9 + - * ( ) = . spazio →`. Sequenze ~50-150
char. Modello ~1-5M params → minuti su M4.

**Metriche**: (1) **accuratezza risposta finale** (exact match) — headline;
(2) **step-validity rate** (frazione di chunk = riduzioni legali dello stato →
cattura mode-blending/allucinazioni); (3) **generalizzazione profondità/lunghezza**
(train depth ≤ D, test > D); (4) one-shot vs diffusion a parità di params.

**Decisioni — design task CHIUSO (2026-06-21, con Valerio)**:
- **Dominio**: ✅ riduzione di espressioni (semplice, completo; ponte verso Track B
  → poi si aggancia la **calcolatrice come tool latente** per i calcoli, e si misura
  se l'offload aiuta).
- **Formato traccia**: ✅ *state-rewrite* (stato esplicito, check facile).
- **Notazione**: ✅ **(b) prefisso / S-expression** `(+ (* (+ 3 4) 2) (* 5 6))`
  (precedenza non ambigua, parsing/validità triviali, future-proof per il tool).
  **LaTeX/Wolfram scartati per la v0** (gonfia vocab/lunghezza, multimodalità di
  superficie da normalizzare, validità costosa, rischio Flex-Trap intra-chunk) →
  rimandati a fase "math reale".
- **Difficoltà**: ✅ start piccolo (profondità 2-4, numeri 0-20, op `+ *`), poi
  allargare/restringere sui risultati.

**Pre-flight RAM (misurato 2026-06-21)**: Mac mini M4 (Mac16,10), **16 GB**, 10 core
(4P+6E). Alla misura: ~0.65 GB unused, **0 swapins / 0 swapouts** (nessuna
pressione). Top consumer = **Claude stesso** (CLI + app + renderer ≈ 3.5 GB) +
Chrome ~0.25 GB. Il toy chiede **<1 GB** → **RAM non è il collo di bottiglia**:
chiudere processi NON è necessario per questo esperimento.

---

## Primo esperimento candidato (il più pulito)
**Task**: valutazione di espressioni aritmetiche multi-step (ground truth da
generatore Python).
- **Baseline A**: core ricorsivo puro — calcola internamente.
- **Sistema B**: stesso core + 1 modulo congelato (addizione/moltiplicazione in
  latent space, pre-addestrato a ~100%). Il core impara a marshalare gli operandi
  e a rileggere il risultato (prima in regime soft).
- **Metrica**: accuratezza vs **lunghezza** dell'espressione (generalizzazione di
  lunghezza), a parità di params del core.
- **Ipotesi**: B generalizza meglio in lunghezza / è più sample-efficient perché
  esternalizza il calcolo esatto invece di approssimarlo nei pesi.
- **Variante**: aggiungere un **buffer** (NTM-style) per tenere i risultati
  intermedi → testare catene di ragionamento più lunghe.

---

## Menu esperimenti (dal turno precedente, ancora validi)
1. **Looped vs feed-forward** su aritmetica → "condensa il ragionamento" il loop?
2. **Tool-offload vs calcolo interno** → la tesi originale, in miniatura.
3. **CoT vs no-CoT vs scratchpad** → classico, utile per tarare setup e baseline.

---

## Stack
- **Framework**: ✅ **PyTorch 2.11 + MPS** (verificato 2026-06-21: `torch` presente,
  MPS available=True; `mlx` NON installato). Scelto PyTorch per ecosistema + riuso di
  codice di riferimento diffusion-LM (BD3-LM / MDLM sono in PyTorch). MLX scartato per
  ora (install + più porting a mano). *(conferma Valerio pending)*
- **Tokenizer**: ✅ char/digit-level nostro (`CharTokenizer`, interfaccia stile HF),
  vocab 24. HF `tokenizers` NON installato → si aggiunge solo se/quando serve la
  superficie linguistica subword.
- Venv: `python3`.
- **Dati**: generatori procedurali in Python; LLM solo per la varietà linguistica.

---

## Domande aperte
- Nome definitivo del progetto (working name: `tiny-reasoner`).
- Primo task del micro-mondo (aritmetica? labirinto? mini-logica?).
- Soft-call vs discrete-call come primo regime (proposta: **soft**).
- MLX vs PyTorch-MPS (verificare cosa è installato).
- Quanto e con che dati pre-addestrare i moduli congelati.

---

## Architettura del codice (estensibile)
Layer dati/tokenizer **COSTRUITO e verificato**; layer modello = prossimo build.
```
tiny_reasoner/
  expr.py        AST + parse/render/evaluate     [estendi: nuovi op in OPS]
  generator.py   espressioni random              [estendi: GenConfig; nuovo dominio = nuovo generator]
  reduction.py   siti riducibili + tracce        [estendi: regole di riduzione]
  serialize.py   formato state-rewrite + VALIDATORE indip.  [contract: validate_trace_text]
  tokenizer.py   CharTokenizer (ABC stile HF)    [estendi: HFTokenizer subword, stessa ABC]
  dataset.py     build dataset + CLI
  -- DA FARE (dopo framework) --
  encoding.py    traccia <-> tensori (mask, pad, chunk via EOC '.')
  model/base.py  ABC realizzatore/seq-model      [oneshot -> diffusion -> core ricorsivo -> tool-calling]
  model/oneshot.py    masked-parallel (baseline che DEVE rompersi sulla multimodalità)
  model/diffusion.py  discrete-diffusion (upgrade)
  model/recurrent.py  core ricorsivo (weight-tying across depth) — Track A backbone
  train.py       loop training (PyTorch + MPS)
  eval/metrics.py final-answer acc, step-validity (usa validate_trace_text), length-gen
  configs/       config esperimento (riproducibilità)
```
**Punti di estensione (il "facile a tutto")**: nuovo operatore → `OPS`; nuova
difficoltà → `GenConfig`; nuovo dominio → nuovo generator+reduction che rispettano il
contract Trace/serialize/validate; nuovo tokenizer → implementa `Tokenizer` ABC; nuovo
modello → implementa `model/base` ABC; tutto pilotato da `configs/`.

## Riferimenti
- Universal Transformer — Dehghani et al. 2018
- Adaptive Computation Time — Graves 2016
- Neural Turing Machine / DNC — Graves et al. 2014 / 2016
- Recurrent-Depth Latent Reasoning — Geiping et al. 2025
- Coconut (Chain of Continuous Thought) — Hao et al. (Meta) 2024
- Toolformer — Schick et al. 2023
- Neural Module Networks — Andreas et al. 2016
- "Frozen" (multimodal few-shot) — Tsimpoukelli et al. 2021
- TinyStories — Eldan & Li 2023
- Physics of Language Models (iGSM) — Allen-Zhu et al.
- Grokking — Power et al. 2022
- nanoGPT — Karpathy
- Block Diffusion / BD3-LM — Arriola et al., ICLR 2025 (arxiv 2503.09573)
- Diffusion-in-Diffusion — 2026 (arxiv 2601.13599); Esoteric LMs (arxiv 2506.01928)
- Large Concept Models — Meta 2024 (arxiv 2412.08821)
- Dynamic Large Concept Models — 2026 (arxiv 2512.24617)

---

## Log
- **2026-06-21** — Creata cartella + design notes. Fase DESIGN, nessun codice.
  Definita la visione (core ricorsivo + moduli congelati chiamati in latent
  space), mappata sul prior art, identificato il nodo cruciale (l'interfaccia) e
  proposto il primo esperimento (aritmetica multi-step, A vs B, regime soft).
  Prossimo: Valerio sceglie task + regime.
- **2026-06-21 (#2)** — Aggiunta traccia "generazione gerarchica" (sequenziale
  tra-frasi, diffusion dentro-frase). Mappata su **BD3-LM** (ICLR 2025) e **Large
  Concept Models** (Meta 2024). Insight chiave: è lo **stesso scheletro** del
  tool-call in latent (core ricorsivo → direttiva latente → realizzatore).
  Confermato tiering tool (basilari in latent / macro testuali). De-risk: core +
  realizzatore non-diffusion prima, diffusion-chunk dopo.
- **2026-06-21 (#3)** — Risolti punto 1 (chunk boundary: EOC appreso, fisso prima)
  e punto 2 (regression-to-mean → il diffusion campiona una moda; per il toy si
  usano token discreti = niente embedding space). **Scoping deciso**: Track A =
  diffusion sequenziale su task semplice ORA; Track B = tool-calling latente,
  separato. Task raccomandato: tracce aritmetiche a step (chunk = step), discrete
  diffusion sui blocchi + AR tra blocchi; primo realizzatore masked-parallel poi
  diffusion. Aperto: scelta finale del task + se realizzatore AR o diffusion al
  primo giro.
- **2026-06-21 (#4)** — Affinamenti Valerio: (a) EOC = il punto `.` (il modello
  decide la lunghezza del chunk mettendo il punto; supervisione gratis, netto in
  dominio controllato). (b) **La multimodalità è proprietà del task**: per un
  reasoner deterministico la regression-to-mean sparisce → diffusion non serve;
  paga solo su target ad alta entropia (superficie linguistica, branching).
  Principio: abbinare generatore ↔ entropia del target. Caveat: imporre ordine
  canonico; il branching resta multimodale. Esperimento: deterministico vs
  superficie-variata per misurare quando il diffusion aiuta.
- **2026-06-21 (#5)** — Valerio: ordine NON fissato (multimodalità voluta) →
  tenere il diffusion. Definito **Task Track A v0**: riduzione di espressioni
  aritmetiche a ordine libero. Precisato il meccanismo per token discreti: one-shot
  parallel mescola le mode (passi invalidi tipo `3*6=30`) = analogo discreto della
  regression-to-mean / "multimodality problem" NAT; il diffusion iterativo si
  impegna su una moda → È il punto dell'esperimento. Ladder one-shot→diffusion ora
  ha senso scientifico. Metriche: final-answer acc, step-validity, length-gen.
  Aperto: formato traccia (proposta state-rewrite), manopole difficoltà, conferma
  dominio.
- **2026-06-21 (#6)** — Chiuse TUTTE le decisioni di design: dominio = riduzione
  espressioni (ponte calcolatrice-tool Track B), formato = state-rewrite, notazione
  = **(b) prefisso/S-expression**, LaTeX/Wolfram scartati per la v0, difficoltà =
  start piccolo. Pre-flight RAM: Mac M4 16 GB, 0 swap, toy <1 GB → RAM non
  vincolante. **Pronti**: prossimo passo = generatore Python (al "vai" di Valerio).
- **2026-06-21 (#7)** — ✅ **Generatore COSTRUITO e verificato.** Pacchetto modulare
  `tiny_reasoner/` (expr · generator · reduction · serialize · dataset) + `tests/`
  (**18/18 OK**, incl. fuzz 1000 tracce + validatore che becca valore/riscrittura
  errati e EOC mancante). Dataset esempio: 300 tracce depth 2-3, steps min/med/max
  = 3/7/7. **Multimodalità confermata**: 1 espressione depth-3 → **71 tracce valide
  distinte** su 200 ordini casuali. `validate_trace_text` = motore della futura
  metrica step-validity. Output esempio: `/tmp/tr_d2_3.{jsonl,txt}`.
  Oss.: con `*` e depth 3 i valori crescono (es. 90000) → più digit da predire; per
  il primo smoke valutare value-range più piccolo o mix con `+` prevalente
  (manopola, non ora). **Prossimo**: harness modello (tokenizer char-level +
  baseline realizzatore one-shot, poi diffusion).
- **2026-06-21 (#8)** — ✅ **Tokenizer costruito** (`CharTokenizer`, char/digit-level,
  interfaccia stile HF, vocab 24, special `<pad>/<mask>/<bos>/<eos>`; `<mask>` pronto
  per masked-parallel/diffusion). Test **25/25**. Framework verificato: **torch 2.11 +
  MPS=True**, mlx assente → scelta **PyTorch+MPS** (conferma Valerio pending). v0
  ristretta a **interi + somme/sottrazioni** (`--ops '+-'`): numeri piccoli (es.
  -17/45/6), risolve anche il problema dei digit grandi. Sample `/tmp/tr_addsub.*`.
  Documentata l'architettura estensibile. Prossimo: `encoding.py` (traccia↔tensori) +
  `model/base` ABC + baseline one-shot.
- **2026-06-21 (#9)** — ✅ **Layer modello costruito** (encoding · model/base+oneshot ·
  eval/metrics · train) — **30/30 test**. Primo training one-shot su MPS: 0.85M params,
  seq 405 (max_ctx 341 + chunk 64), 20128 esempi. **Misurato: ~135s/epoca** (mia stima
  1.5-3min era 5× ottimista — seq² + overhead MPS; lezione: misurare 1 epoca PRIMA di
  stimare). loss 1.87→1.64 a ep2, TF chunk-acc 0.000 (metrica severa + fatica attesa
  del one-shot; il segnale vero è il rollout step-validity a fine run).
  **Piano O10 SENZA ridurre modello/qualità** (waste-elimination, non shrink):
  (1) **length-bucketing** — seq 405 è quasi tutto padding, attention O(seq²) sprecata
  → batch pad alla propria lunghezza [leva #1]; (2) precompute tensori 1 volta (no
  collate Python per-step); (3) batch 256-512 (amortizza overhead MPS); (4) bf16
  autocast; (5) fast-path SDPA (nested-tensor off per norm_first). **Metodo: profilare
  prima** (collate vs fwd vs bwd), applicare leva top, ri-misurare. Modello invariato
  (0.85M, d128/4L).
- **2026-06-21 (#10)** — Run depth2-3 completato: loss 1.87→1.46, rollout/chunk-acc
  **0.000**. **Diagnostico (no retrain)**: plumbing valutazione VERIFICATO (decode
  roundtrip 234/234; perfect-rollout 1.0/1.0) → 0.000 è REALE, non bug. Cause: (a)
  undertrained; (b) **confound**: chunk state-rewrite ~80% copia → il one-shot fallisce
  sulla copia, sommerge la multimodalità; (c) niente ckpt/sample dump. **Bench MPS
  sicuro** (modello invariato d128/4L): seq è IL costo — batch32 seq150 **48ms/step**
  (MPS) vs CPU 123ms; batch grandi @seq405 → **9GB wired → thrashing** (RAM 16GB
  tirata, tenere batch piccoli). → depth-2 dà già ~10× sul loop. Aggiunti
  `check_reduction_only`, `current_state_from_context`, `single_step_metrics`,
  `dump_samples`, checkpoint+sample-dump in train.
- **2026-06-21 (#11)** — ✅ Retrain **depth-2** (2500 tr, batch 32, 8 ep, seq ~131).
  **Timing AZZECCATO**: 10.3s/epoca (predetto ~11), ~2min. loss 1.68→0.80. Rollout
  step-validity 0.000, **single-step reduction-validity = 1.5%** (interpretabile).
  **Sample dump = failure mode chiaro**: struttura imparata (siti riducibili VERI +
  skeleton `(op a b)=v ; stato .`) ma fallisce su (a) **coerenza token** (garbling
  `=--`,`)))`,doppi = **mode-blending da predizione parallela = ipotesi CONFERMATA**);
  (b) **aritmetica** (14+8=20 invece di 22). Ckpt `/tmp/tr_oneshot_depth2.pt`. Baseline
  = FLOOR reale. **Prossimo: realizzatore discrete-diffusion** (refinement iterativo →
  fix garbling) vs one-shot su reduction-validity. Aritmetica → motiva Track B.
- **2026-06-21 (#12)** — **Markov context (idea Valerio) = VINTO**: contesto = solo
  stato corrente (task memoryless) → seq 405→62, epoca 135s→~4s (~30×). Confronto
  one-shot vs diffusion (depth-2 markov, 12 ep): diffusion **loss più bassa** (0.33 vs
  0.64) ma **GENERA PEGGIO** (reduction-validity 1.5% vs one-shot **6%**); sample più
  garbled. Diagnosi (no retrain, steps 4/8/16/36): rv 0.9-1.4% → **non è lo schedule**,
  il collo è la **ri-emissione discreta/copia** dello stato in token coordinati.
  Checkpoint `/tmp/tr_{oneshot,diffusion}_depth2.pt`.
- **2026-06-21 (#13) — IDEA ARCHITETTURA Valerio (da esplorare, prossima fase)**:
  loop ricorrente dove ogni step è un **diffusion che riscrive TUTTO lo stato**,
  passando tra step solo il **LATENT** (non il testo), decodificabile per **audit**.
  = latent recurrent reasoning (Coconut / recurrent-depth) + update diffusion + spazio
  decodificabile (LCM/SONAR-like). **PRO**: evita il garbling da copia discreta (proprio
  ciò che ci ha fregato al livello testo). **CONTRO**: deriva degli errori nel latente
  continuo (niente re-ancoraggio; gli stati discreti sono auto-correttivi/checkpoint) +
  audit solo se i latenti restano sul manifold decodificabile. **Via pragmatica**:
  ragiona in latente ma RI-ANCORA periodicamente a uno stato discreto valido
  (decode+re-encode) → corregge deriva + audit gratis. Build più grosso: encoder +
  transizione latente diffusion + decoder + training nel latente.
- **2026-06-21 (#14)** — **Analisi errori (no retrain, 1200 step)**. RISULTATO CHIAVE:
  one-shot sito-giusto = **50% con 1 scelta (deterministico) vs 0% con 2 scelte
  (multimodale)** → multimodalità CONFERMATA quantitativamente come causa del fallimento
  del parallelo (ipotesi centrale del progetto). Breakdown one-shot: malformato 67% |
  sito 33% | valore 6% | copia 11% | full 3% (errori a cascata forma→sito→aritmetica→
  copia). Diffusion: **malformato 96%** → campionamento iterativo ROTTO (mismatch
  train/inferenza: token rivelati VERI in training, self-generati in inferenza →
  garbage propagato). Bug fixabile, non bocciatura. **Precisione**: fp32. Quantizzare/
  prunare ORA = **PREMATURO** (modello 0.85M; fase "funziona?" non "efficienza";
  quantizzazione = asse diverso dalla tesi architetturale). **Reco**: prima del latente,
  FIXARE il sampling diffusion (es. remasking dei low-confidence / self-conditioning)
  per un test equo sul multimodale.
- **2026-06-21 (#15)** — Diffusion FIXATO (bug trovati: (a) attenzione blocco
  inconsistente train/inferenza, (b) sampler senza remasking → riscritto MaskGIT cosine
  + remasking). Fix reali ma marginali: malformato 96→89%, rv 1.5→2.5%; **resta molto
  sotto il one-shot** (rv 6%, malf 67%), sample ancora garbled. Hp NON confermata.
  Breakdown: one-shot full 3% vs diffusion 0%; caso a 2 siti entrambi ~0%.
  **LETTURA: riprodotto il Flexibility Trap** (paper giorno 1) a scala-giocattolo: la
  generazione parallela/diffusion fatica sulla struttura sequenziale rigida; il refinement
  non recupera. **Mai testato l'AR puro** (probabile vincitore). **Conseguenza: rafforza
  la via LATENTE** (il garbling è artefatto della sintassi discreta; nel latente non c'è
  sintassi da rompere). Decisione aperta: (1) AR baseline per inchiodare, (2) pivot
  latente, (3) milestone. Reco: 1 poi 2.
- **2026-06-21 (#16) — REVIEW Opus (verdetto netto, ci corregge)**: l'esperimento NON può
  rispondere a diffusion-vs-oneshot: entrambi 2-6% per **ARTEFATTO della COPIA**, non per
  l'approccio → "Flexibility Trap riprodotto" era PREMATURO (ereditato dal confound).
  **Causa dominante = formato state-rewrite**: ogni passo ri-emette lo stato con una
  sottoespr sostituita da stringa di LUNGHEZZA DIVERSA → shift di tutti i char a valle; la
  predizione parallela posizione-indipendente NON può fare copia a lunghezza variabile
  (~80% dei token). Il "0% con 2 siti" è SINTOMO di questo, non finding sulla multimodalità.
  Loss 0.43vs0.64 insensato (obiettivo diffusion più facile). Bug residuo probabile:
  gestione LUNGHEZZA (L fisso/target variabile → "contenuto giusto, lunghezza sbagliata").
  Aritmetica multi-cifra = confound. Rango: (1) formato-copia dominante (2) parallelo
  entangled (3) undertraining secondario (4) size improbabile — **NON scalare**.
  **PIANO reviewer-endorsed**: (1) **formato EDIT** = output solo sito scelto + valore, la
  sostituzione la fa il codice (elimina la copia, isola il ragionamento); (2) togliere
  aritmetica (single-digit o tool/oracolo → misurare solo site-selection); (3) **AR baseline
  come controllo** (atteso >95% depth-2; se no = bug profondo); (4) ri-confronto oneshot vs
  diffusion sul formato pulito; (5) poi scala/latente. NB: diagnostico bigger/longer one-shot
  (boj85d1m3) ora solo confermativo.
- **2026-06-21 (#17)** — Diagnostico bigger/longer (one-shot 4.77M, 30 ep, formato rewrite):
  rv **63.5%** (era 6%!), full-step 57.5%, TF 0.567 → **size+training erano fattori GROSSI**
  (il reviewer li sottostimava; il 6% era soprattutto undertraining+too-small, non solo copia).
  **Formato EDIT implementato** (target = solo `(op a b) .`, il codice applica la riduzione;
  chunk_len 37→13; nuovi: build_edit_examples, check_edit, single_step_edit, rollout_edit,
  flag --format in train). **RISULTATO PULITO edit_site (no copia/aritmetica) → IPOTESI
  CONFERMATA**: rv globale one-shot 77% / diffusion 77% (era 6%). Per n.siti: **1 sito
  (determ.) one-shot 100% / diffusion 88%; 2 siti (MULTIMODALE) one-shot 30% / diffusion
  55%** → il diffusion batte il one-shot ~2:1 sulla multimodalità (coordinazione iterativa
  vs mode-blending); one-shot perfetto sul deterministico. final-answer oneshot 31% /
  diffusion 40%. Cautela: 1 run (seed 0), ripetere su più seed. Ckpt
  /tmp/tr_{oneshot,diffusion}_edit_site.pt. **Prossimo: AR baseline** (atteso ~100% anche
  multimodale = tetto contro cui misurare).
- **2026-06-21 (#18) — CONFRONTO A TRE × 3 SEED (edit_site, multimodalità isolata)**:
  AGGREGATO 1 sito / 2 siti → one-shot 100% / **29%**; diffusion 88% / **56%**; AR 100% /
  **68%**. Per-seed 2 siti: oneshot 30/28/28 (stabile), diffusion 55/49/64, AR 58/81/63.
  **ORDINAMENTO ROBUSTO: AR > diffusion > one-shot sulla multimodalità.** Ipotesi centrale
  CONFERMATA (diffusion batte one-shot ~2:1 sul multimodale: 56 vs 29); AR = tetto (68,
  ordine sequenziale aiuta = Flexibility Trap sfumato); one-shot mode-blending reale e
  stabile (~29%). Caveat: il caso 2 siti è anche lo stato più complesso (primo passo) →
  calo 100→68 AR mescola multimodalità+complessità, ma il confronto è sugli STESSI stati →
  isola l'architettura. Codice nuovo: model/ar.py (ARRealizer causale + teacher forcing),
  collate_ar, /tmp/exp_3way.py. **MILESTONE**: l'esperimento ora misura il ragionamento.
  Prossimi: (a) aritmetica asse separato (edit_val), (b) scala profondità/modello, (c)
  via LATENTE (idea Valerio).
- **2026-06-21 (#19) — PUNTO STRATEGICO (Valerio): per UTILITÀ serve 100% calcoli**.
  Verità: una rete neurale non sarà MAI 100% sul calcolo esatto (approssima), nemmeno
  scalando. → "100% corretto" NON si ottiene con modello più grande, ma con
  **decomposizione neuro-simbolica**: la rete fa il FUZZY (scelta del passo/pianificazione),
  un TOOL deterministico (calcolatrice/codice) fa il calcolo esatto + la sostituzione →
  100% per costruzione. Lo facciamo già a metà (il codice applica la riduzione nel formato
  edit). = la tesi originale di Valerio (modello piccolo che ragiona + sistemi esterni).
  **Scalare**: serve a VALIDARE l'ordinamento (regge a depth 3-4 / modelli grandi?) non a
  scoprire (scalando i gap si comprimono verso il tetto). **Reco rotta**: (1) TOOL-USE
  calcolatrice sul formato edit (sblocca 100% calcoli, alto valore basso rischio) →
  (2) depth 3-4 (rigore) → (3) via latente (scommessa architetturale). In attesa scelta.
- **2026-06-21 (#20) — STEP 2 tool-use (calcolatrice + verifica + retry)** [git step 2].
  END-TO-END final-answer vs retry (200 problemi, temp 0.7): one-shot 29/32/45/60%,
  diffusion 36/46/50/56%, **AR 61/75/88/94%** (retry 1/2/4/8). Verifica+retry FUNZIONA:
  l'AR arriva al 94% (verso 100%). Aritmetica già 100% (codice); i guadagni vengono dal
  verificatore (tool) che becca scelte invalide → retry = decomposizione neuro-simbolica.
  one-shot/diffusion plafonano più in basso (proposte più spesso invalide). PER IL 100%:
  (1) più retry, (2) base meglio allenata (AR retry=1 solo 61% = undertrained), (3)
  FALLBACK deterministico (tool conosce reducible_sites → 100% garantito; metrica =
  autonomia del modello 94% vs tool 6%). Codice nuovo: tools.py (calculator), temperature
  in realize (3 modelli), rollout_retry, experiments/step2_tooluse.py. Aperto: (a) fallback
  → 100%, (b) alzare la base, (c) depth 3-4.
- **2026-06-21 (#21) — STEP 3 scaling** [git step 3] (small 0.8M vs medium 4.8M, 25 ep,
  seed 0). 2siti / auto-r1 / auto-r8: one-shot 27/23/63 → 33/26/59; diffusion 66/55/81 →
  67/63/82; AR 62/62/93 → 70/69/91. **CONCLUSIONI**: (1) **lo scaling rende poco** sul task
  pulito (6× params → ~+7pt); il collo è l'APPROCCIO non la capacità (diverso dal formato-
  copia dove la capacità aiutava la fotocopiatura). (2) **Correzione onesta**: AR ≈ diffusion
  (vicini ~60-70% sul multimodale); il "AR >> diffusion" di #18 era dentro il rumore-seed.
  Robusto: one-shot nettamente peggio, AR~diffusion sopra. (3) one-shot limitato
  STRUTTURALMENTE dal mode-blending (né scaling né retry lo salvano, ~30%/~60%). (4) per
  UTILITA: AR piccolo + tool + retry già ~93% autonomia → scalare non è la leva.
  **Implica**: il discreto plafona → motiva la VIA LATENTE (ricerca); per l'utilità serve un
  TASK VERO. Bivio: A) latente (nuova architettura), B) task reale neuro-simbolico.
- **2026-06-21 (#22) — STEP 4 via latente, fase A: AUTOENCODER** [git step 4]. stato
  (sequenza token) ⟷ z (d_latent 64) via encoder mean-pool + decoder AR condizionato su z.
  **Ricostruzione ~93% su stati MAI visti** (recon-val, picco 94%; recon-train ~97-99%) →
  spazio latente DECODIFICABILE (audit OK), base solida. Bug trovato+fixato: la generazione
  allungava la sequenza (mismatch col teacher-forcing a lunghezza fissa) → niente EOS →
  garbage; fix = generazione a lunghezza fissa come l'AR (overfit 40/40 dopo fix). Codice:
  model/latent.py (LatentAutoencoder), experiments/step4_latent.py. **Fase B (step5) in
  corso**: transizione MSE z→z' + test regression-to-mean sul multimodale.
- **2026-06-21 (#23) — STEP 5 via latente fase B: transizione MSE + test multimodalità**
  [git step 5]. Validità prossimo-stato decodificato: **1 sito (determ.) 31% | 2 siti
  (multimodale) 1%** (gap 30×). (1) **REGRESSION-TO-MEAN CONFERMATA**: la MSE media i due z
  validi → decode né l'uno né l'altro (es. stato `(- (- 11 18) (- 10 17))`, validi
  `(- (- 11 18) -7)`/`(- -7 (- 10 17))`, decode `(- -11 (- 7 18))`). (2) **SCOPERTA**: anche
  il deterministico è basso (31%) → **il latente continuo+decoder è FRAGILE** (piccolo
  errore in z → decode sbagliato; niente rete di sicurezza del discreto = errori non si
  ri-ancorano, come previsto al turno 1). Implica: latente difficile per 2 motivi distinti
  (multimodalità→serve diffusion/sampling nel latente; fragilità→serve latente robusto es.
  VQ). Il discreto neuro-simbolico (step1-3) funziona perché ogni stato è un checkpoint
  valido auto-correttivo — il latente perde questo. Codice: experiments/step5_latent_transition.py,
  Transition (MLP MSE). Prossimo: fase C diffusion-in-latent (chiude la domanda), o conclusione.
- **2026-06-21 (#24) — STEP 6 via latente fase C: diffusion-in-latent vs MSE** [git step 6].
  Validità prossimo-stato: MSE 32%(1sito)/0%(2siti); **diffusion-in-latent 0%/0% (peggio!)**.
  Il DDPM nel latente NON risolve: il sampling dà z' nella regione giusta ma non abbastanza
  preciso per il decoder FRAGILE → 0%. **CONCLUSIONE latente**: il collo NON è (solo) la
  regression-to-mean ma la **FRAGILITA del latente continuo+decoder** (ipersensibile, nessun
  re-ancoraggio). Codice: model/latent.py LatentDiffusion, experiments/step6_latent_diffusion.py.
- **2026-06-21 (#25) — RASSEGNA biblio/github** (validano i filoni + vie d'uscita):
  **dLLM** (github ZHZisZZ/dllm) = codebase pronto diffusion discreta (MDLM/BD3-LM/Edit Flows)
  + reasoning + diffu-GRPO → riusabile ("Edit Flows" parente del nostro formato edit).
  **Coconut** (wassname/coconut, arxiv 2412.06769): tiene il latente multi-path e NON decodifica
  mid-reasoning → schiva la brittleness. **LatPlan/"Classical Planning in Deep Latent Space"**
  (Asai 2017): autoencoder → latente DISCRETO/binary + planner = risposta diretta alla nostra
  FRAGILITA (latente discreto/VQ robusto). **Recurrent-depth** (Huginn/Ouro) = core ricorsivo.
  **PEIRCE/LLM-ARC/survey "Trust but Verify"** = il nostro step2 (generate-verify-retry) è
  pattern noto. → 2 vie d'uscita brittleness: (1) latente discreto VQ (LatPlan), (2)
  non-decodificare-mid (Coconut).
- **2026-06-21 (#26) — STEP 7 via latente A: VQ DISCRETO (product-VQ)** [git step 7].
  recon-val VQ **21%** (vs AE continuo 93%!) → il VQ-AE memorizza train (overfit 40/40) ma
  NON generalizza: il collo DISCRETO non interpola (combinazioni di codici nuove non
  decodificano). Validità transizione (CodeTransition AR sui codici): 1sito 5% / 2siti 0% →
  PEGGIO del continuo. **LEZIONE**: tensione vera — continuo generalizza (93%) ma fragile;
  discreto robusto-per-stato ma non generalizza (21%). Nessuno vince facile = perché il
  latent reasoning è difficile. Caveat: VQ spingibile (più codici/EMA/dati) ma a parità
  budget il gap è enorme. Il discreto-a-token neuro-simbolico (step1-3, ~94%) resta il
  vincitore. Codice: model/latent.py ProductVQ/VQAutoencoder, experiments/step7_vq_latent.py.
- **2026-06-21 (#27) — STEP 8 core RICORSIVO (recurrent-depth, idea Valerio)** [git step 8].
  Blocco 2-layer iterato R volte (weight-tied), 0.41M params (metà AR). Validità multimodale
  (2 siti) al variare di R test-time: R=1 28% → R=2 **63%** → R=4 61% → R=8 58% (1-sito
  54/100/100/98%). **(1)** iterare AIUTA molto (R=1→R=2: 28→63%) = test-time compute
  confermato. **(2)** parameter-efficient: 0.41M (½ AR) matcha l'AR (100%/68%) → weight-tying
  + iterazione, idea del core ricorsivo VALIDATA. **(3)** plateau a R=2 (task facile; depth
  3-4 servirebbe R alto). Caveat: matcha ma non batte l'AR sul multimodale (~63 vs 68) — il
  tetto ~60-68% è del task/approccio. **CONTRASTO**: A (VQ) fallito, D (ricorsivo) riuscito.
  Codice: model/recurrent.py, experiments/step8_recurrent.py.
- **2026-06-21 (#28) — STEP 9a core ricorsivo su depth 2-3, sweep R** [git step 9a].
  Validità per n.siti (1/2/3/4) a R=1/2/4/8/16: R=1 59/22/20/20 → R=2 99/87/82/82 →
  R=4 100/90/79/76 → R=8 98/80/67/59 → R=16 32/8/7/4. **(1)** iterare aiuta tantissimo e DI
  PIÙ sui casi duri (gain R=1→R=2: +40 su 1-sito vs +62/65 su 3-4 siti). **(2)** **R NON
  estrapola** in setup naive: R=8 peggio, R=16 collassa (blocco iterato oltre il training
  diverge); Huginn estrapola con training R-randomizzato, che NON abbiamo fatto. **(3)**
  ceiling multimodale persiste (3-4 siti ~76-82% a R ottimo). = conferma fenomeni noti
  (Universal Transformer/ACT/Huginn) + limite onesto. **META** (domanda Valerio): stiamo
  riproducendo letteratura nota; valore vero = integrazione agentica (9b) o benchmark
  standard. Codice: experiments/step9a_recurrent_depth3.py.
- **2026-06-21 (#29) — STEP 10 backbone ATTENTION-FREE (SSM stato-fisso)** [git step 10].
  SSM minimale (ricorrenza diagonale gated, stato di=256, attention-free, puro PyTorch MPS,
  6.4s/epoca depth-2 = fattibile), 0.54M params, edit_site depth-2. Validità: **1 sito 99%,
  2 siti (multimodale) 35%** (rif. step1: one-shot 100/29, diffusion 88/56, AR 100/68).
  **LETTURA**: la base attention-free RAGIONA (deterministico 99% = come i transformer) MA
  sul multimodale (35%) sta dietro ad AR (68%)/diffusion (56%), sopra one-shot (29%). Causa:
  lo **stato diagonale compresso perde la struttura precisa** per scegliere+ricopiare UNO
  specifico sotto-albero tra più siti (l'attenzione accede a ogni posizione, l'SSM no).
  → base FUNZIONA; il gap multimodale indica DOVE migliorare = **espressività dello stato**
  (leve: expand/di, stato non-diagonale Mamba-style, selettività). Conferma empirica del
  collo dello stato fisso. Codice: model/ssm.py, experiments/step10_ssm.py.
- **2026-06-21 (#30) — STEP 11 SSM + RICORSIVITA (recurrent-depth)** [git step 11]. Blocco
  2-layer SSM iterato R volte, 0.28M params. Validità 1sito/2siti a R=1/2/4/8: 2/2, 37/13,
  **99/33**, 42/11. **VERDETTO (intuizione Valerio CONFERMATA)**: (1) la ricorsività **NON
  migliora il multimodale** (33% a R=4 ≈ plain SSM 35%) → il collo è l'**espressività dello
  STATO**, non la profondità; iterare non dà più memoria. (2) **parameter-efficient**: 0.28M
  (½ del plain SSM 0.54M) stesso risultato → la ricorsività compra params, non capacità di
  stato. (3) **R non estrapola** (R=8 collassa) — come step9a, serve training R-randomizzato.
  → leva per il multimodale = **stato** (expand/non-diagonale), non ricorsività. Codice:
  model/ssm.py (param R), experiments/step11_recurrent_ssm.py.
- **2026-06-21 (#31) — SVOLTA TASK: si abbandona la riduzione aritmetica, si adotta la
  "mini-VM a registri bounded + tabella esterna" (decisione Valerio, review Opus).**
  MOTIVO: l'aritmetica è confluente → policy degenere ("primo sito") ottima → l'auto-inganno
  NON veniva dall'unicità-risposta ma dal misurare un successo LOCALE (passo valido) su task
  dove ogni passo locale-valido vince. CURA = misurare il successo GLOBALE (risposta finale
  esatta), risposta-unica solo per renderla ben definita. TENSIONE esplicitata (Opus): OPZIONE 1
  (esecuzione affidabile, collasso ok) vs "vero ragionamento/search" sono in conflitto; la
  search sarebbe un CONFOUND sopra ciò che vogliamo misurare (lo stato fisso sopravvive alle
  chiamate-tool ripiegate, in profondità?). TESI ONESTA adottata: *esecuzione tool-augmented
  affidabile a stato/contesto bounded + estrapolazione in depth* (NON "tiny model che ragiona").
  Difficoltà GENUINA senza rompere la risposta-unica, 3 leve: (1) fan-out/sotto-risultati
  condivisi → DAG → working-set = PEBBLING NUMBER (stato fisso ≠ stack); (2) pianificare
  l'ORDINE di valutazione sotto budget di stato (= scelta di ragionamento vera, no confluenza
  answer); (3) opcode/operandi NELLA tabella → discovery+eval online (tool load-bearing).
  REFRAME: registri = stato fisso, tabella = tool → "bounded-state" letterale; aggancio a
  learning-to-execute/RASP, differenziazione da NTM/Memory-Net (lì memoria appresa/append; qui
  esterna + fold in stato fisso). LEVA CALIBRATA upgrade: capacità registri ↔ max pebbling
  risolvibile. METRICHE anti-auto-inganno: accuracy finale esatta SINGLE-SHOT (no retry in
  harness di misura), mod-p (guessing 1/p), tabella alta-entropia per-problema, TOOL-ABLATION
  (corrompi tabella → deve crollare), baseline solo-struttura a chance, accuracy(depth, pebbling)
  con train≤k/test>k. ESPERIMENTO-KILLER (il "paper"): curva di crossover fold-in-stato vs
  append-al-contesto al crescere della profondità. RISCHIO #1: budget di stato troppo generoso
  → task triviale → maestro vacuo → calibrare il generatore al BORDO della capacità.
  SCOPE: B1 (albero, opcode fissi, operandi-da-lookup) → B2 (DAG fan-out + opcode-in-tabella)
  → B3 (+pianificazione ordine), in sequenza.
- **2026-06-21 (#32) — B1 GENERATORE VALIDATO** (smoke test /tmp/b1_genprobe.py, fig
  /tmp/b1_genprobe.png). p=97, n_symbols=16, depth∈[2,5], N=30k. Sanity check TUTTI ok:
  [1] risposta uniforme (max-bin 0.0117 vs 1/p 0.0103, 97/97 bin); [2] decorrelazione
  superficie (corr risposta↔#nodi/depth/ershov tutte <0.003); [3] baseline solo-struttura
  0.0117 = chance; [4] tool load-bearing (risposta cambia 98.8% ricampionando la tabella).
  Manopola difficoltà = numero di Ershov/Sethi-Ullman (registri minimi): a depth[2,5] sta su
  ershov 3 (61%) / 4 (36%) / 5 (3%) → per calibrare "al bordo" spingere verso alberi
  bilanciati (ershov↑). Repr: prefisso con foglie simboliche (riusa expr.py-style). DATI
  PRONTI prima di ogni modello (lezione #1). PROSSIMO: wiring B1 nell'infra reale + studente.
- **2026-06-21 (#33) — B1 APPEND-ARM one-shot = FALLIMENTO INFORMATIVO (correzione disegno).**
  Smoke /tmp/b1_append.py: contesto = programma (valori risolti 'eval' o tabella inline
  'lookup'), target = RISPOSTA FINALE a 2 cifre one-shot, AR(0.82M)+SSM(0.55M), depth 2-4.
  RISULTATO: **eval arm a CASO** (0.8% ≈ 1/97) per entrambi i modelli (25/16 epoche). Lookup
  arm killato (destinato a caso, SSM lento a T=174). SANITY discriminante /tmp/b1_sanity.py:
  depth-1 'a op b mod 97' con split train/test sulle coppie → **test 99.8% (train 100%),
  grokking entro ep30**. CONCLUSIONE: NON è un bug (pipeline/encoding/metrica corretti; una
  singola op modulare si impara e GENERALIZZA); il fallimento depth 2-4 è **profondità +
  one-shot** = lezione #3 confermata sul nuovo task (no calcolo esatto multi-step one-shot).
  ERRORE MIO: ho operazionalizzato "metrica = risposta finale" come ONE-SHOT, rimettendo sulla
  rete il pezzo che il progetto ha già dimostrato dover delegare al tool. mod-p peggiora
  (risposta pseudo-casuale, no appiglio magnitudine). CORREZIONE: B1 va reso **STEP-WISE col
  tool** (= formato EDIT collaudato steps 1-3, model sceglie il sito/lookup, il codice calcola
  mod-p e RIPIEGA il valore nello stato) e la metrica = **risposta finale via rollout greedy
  della traccia, single-shot per-passo, no retry in headline**. Il "tool-folding" diventa
  naturale (lookup + reduce che si ripiegano). Riusa reduction.py/serialize.py(check_edit)/
  build_edit_examples + rollout (step2). PROSSIMO: wiring B1 step-wise (simboli+tabella+mod-p
  sopra l'infra edit esistente) + rollout final-answer.
- **2026-06-21 (#34) — B1.0 STEP-WISE mod-97 baseline (/tmp/b1_stepwise.py).** Riusa
  build_edit_examples/check_edit/rollout_edit con OPS mutato in-place a mod-97. depth 2-4,
  2500 traces (20720 esempi edit), val 300, metrica = risposta finale rollout. **AR (0.81M,
  25ep): GREEDY 61.3% / retry4 92.0% | d2 95% d3 72% d4 15%** → SANO, combacia con lo storico
  (step-wise+tool funziona su mod-p; il one-shot #33 era a caso). EFFETTO PROFONDITÀ netto
  (errori compongono sui passi). **SSM (0.55M, 16ep): GREEDY 3.3% / retry4 4.7% | d2 9% d3 0
  d4 0** = QUASI ZERO, inatteso. ⚠️ ANALISI: NON concludere nulla sull'SSM — (1) UNDERTRAIN
  by-design (16ep vs AR 25ep, dato a SSM meno budget per risparmiare tempo) su task più duro
  (mixed depth 2-4, ctx lungo); CONFLITTO con step10 dove il plain SSM faceva depth-2
  single-step VALIDITY 99% (ma: 20ep su depth-2 ONLY). Quasi certo undertraining, NON
  fondamentale. (2) BLOCKER VERO: **runtime 3380s = 56min**, dominato dal loop-su-T in Python
  dell'SSM (ssm.py scansione sequenziale, T≈121). Impraticabile per iterare (B1.1/B1.2/B2
  peggiorano). DECISIONE PENDENTE (proposta a Valerio): **vettorizzare la scansione SSM**
  (parallel/associative scan, numericamente stabile, smoke-test vs loop) in ssm.py → studente
  primario, sblocca tutto → poi ri-allenare SSM con budget pari ad AR e avere la baseline vera.
  Diagnostica veloce alternativa: single_step_edit validity per-depth (1 realize/esempio).
  AR baseline da tenere: 61/92, d2 95/d3 72/d4 15.
- **2026-06-21 (#35) — DIAGNOSTICA opzione 3 (/tmp/b1_diag.py): SSM < AR a budget PARI.**
  20ep uguali, depth 2-3. STEP-VAL per profondità stato: AR d1 100/d2 84/d3 45; **SSM d1 66/
  d2 34/d3 6**. ROLLOUT greedy: AR d2 38/d3 0; SSM d2 0/d3 0. VERDETTO: NON era solo
  l'handicap di epoche — a budget pari l'SSM è sotto a OGNI profondità (già d1=copia banale:
  66 vs 100) → svantaggio architetturale REALE su questo formato edit-COPIA (coerente step10:
  attenzione=accesso posizionale, stato diagonale no). CAVEAT: entrambi undertrained in config
  veloce (AR d2 38 qui vs 95 in B1.0); SSM più piccolo (0.54 vs 0.81M). NUANCE CHIAVE: il
  formato 'ricopia sotto-espressione come testo' FAVORISCE l'attenzione; la scommessa SSM è il
  FOLD (B1.2, ripiegare valori nello stato), non copiare testo → il test giusto per l'SSM non
  è ancora stato fatto.
- **2026-06-21 (#36) — SSM SCAN VETTORIZZATO (patch ssm.py) + profilo.** Profilo
  (/tmp/b1_profile.py) full config: AR train 24s/ep, SSM train **171s/ep** (~7×); rollout
  ECONOMICO per entrambi (greedy ~0.7s/100, retry4 ~1.5-2.2s/100) → il collo è il TRAINING
  SSM, non il rollout (mia ipotesi rollout=collo SBAGLIATA). Causa: backward sul grafo autograd
  profondo T=121 (loop srotolato). FIX: sostituito il loop-su-T in SSMLayer.forward con SCAN
  PARALLELO Hillis-Steele (~log2(T) passi). Correttezza: errore vs loop ~1e-7 (/tmp/scan_smoke.py).
  Timing fwd+bwd (/tmp/scan_bwd.py): loop 520ms → parallel **139ms/step = 3.7×**. (NB: forward-
  only il parallelo è più LENTO — il guadagno è tutto nel backward, grafo log2(T) vs T.) Tutti
  i 30 test passano. SSM ora ~46s/ep (era 171). ETA SSM-a-convergenza B1.0 (~45-50ep): ~35-40
  min (era ~115). PROSSIMO: run convergenza SSM su B1.0 (verdetto equo) → poi B1.2 fold (test
  vero dello stato fisso).
- **2026-06-21 (#37) — VERDETTO SSM + REFRAME ARCHITETTURALE (correzione punto 1).**
  Run convergenza /tmp/b1_ssm_converge.py: SSM 50ep full B1.0 (41s/ep, 2080s). Curva greedy:
  ep10 0 / ep20 4.2 / ep30 9.2 / ep40 7.9 / **ep50 11.7%**; per depth d2 0→31%, **d3 e d4
  inchiodati a 0%**; retry4 finale 18.3%. vs AR (25ep) 61.3/92.0, d2 95/d3 72/d4 15. VERDETTO:
  NON undertraining — l'SSM puro (diagonale) è strutturalmente fuori gioco sul formato edit-
  copia (non chiude nulla oltre depth-2). Conferma definitiva step10. **REFRAME (errore
  concettuale nel punto 1 da correggere):** la scelta 'SSM primario perché attention-free'
  confondeva due cose: (1) il CONTRIBUTO vero = CONTESTO BOUNDED (il fold non fa crescere il
  contesto) → risolve il quadratico da APPEND dei tool-output; (2) 'attention-free per-step' =
  proprietà SSM utile SOLO se il contesto è lungo. Ma nel regime fold il contesto è BOUNDED per
  costruzione → l'attenzione su uno stato bounded è O(bounded²)=costante → 'attention-free' NON
  è richiesto. Anzi: l'attenzione dà accesso posizionale (copia/lettura precisa dello stato),
  che è proprio ciò che manca all'SSM. LIT concorda: il target BIBLIO 'Tiny Recursive Reasoning
  with Mamba-2' è un IBRIDO Mamba+attenzione (pure-SSM non basta). CONSEGUENZA: lo studente
  primario dovrebbe essere un modello con ATTENZIONE su stato BOUNDED + ricorrenza + tool-fold
  (abbiamo RecurrentRealizer = transformer ricorsivo weight-tied), NON l'SSM puro. SSM resta
  come controllo. Il contributo (bounded-context fold) sopravvive ed è più pulito con attenzione.
  DECISIONE PENDENTE (Valerio): rivedere studente primario SSM→ricorsivo-attenzione? + andare a
  B1.2 fold con AZIONE COMPATTA (puntatore al sito, non testo copiato) per togliere il confound
  copia. Offerto check Opus (reverse di una scelta del punto 1).
- **2026-06-21 (#38) — REVIEW OPUS: boccia tutte e 3 le opzioni, 2 falle profonde.**
  FALLA 1 (verdetto SSM contaminato): il crollo SSM è su un task di COPIA-token; la debolezza
  SSM su copia/associative-recall è la cosa più documentata in lit (Jelassi "Repeat After Me",
  induction heads). E sto per BUTTARE il formato-copia (azione compatta). → "SSM-primario era
  sbagliato" è dedotto da dati contaminati = INVALIDO. Il dato dice "SSM non copia", non "SSM
  non ragiona". FALLA 2 (il task NON stressa il contributo): nella mini-VM l'output-tool
  SOSTITUISCE una sotto-espr → la riduzione RIMPICCIOLISCE lo stato → NESSUNA pressione ad
  appendere da neutralizzare. Lo stato è bounded PER NATURA DEL TASK, non grazie al fold →
  dimostro il caso facile dove il bounding è gratis. Inoltre il task è MARKOVIANO sullo stato
  testuale osservabile → rileggere il testo ogni step rende lo stato latente RIDONDANTE → il
  fold latente non porta NIENTE di misurabile qui. Q1: la decomposizione A(bounded)≠B(attention-
  free) è GIUSTA, ma confondo due "bounded": #1 lunghezza-testo bounded (ce l'ho, = "ReAct
  scratchpad con garbage collection" = THIN) vs #2 STATO-LATENTE bounded (tensore dim-fissa dove
  il valore-tool è SCRITTO senza serializzare a testo) = IL GAP DEL SURVEY. La novità difendibile
  esiste SOLO col fold latente (#2). Q3: il RecurrentRealizer NON è bounded nel senso giusto
  (itera lo stesso testo R volte = R·O(n²), n cresce con la difficoltà). OGGETTO CORRETTO:
  blocco ricorsivo weight-tied + SET FISSO DI SLOT LATENTI (dim costante) + self-attn sugli slot
  + cross-attn su finestra bounded + FOLD = scrittura gated del valore-tool in uno slot (no
  riserializzazione); depth = n. iterazioni (≈ Perceiver/slot-attention + recurrent-depth +
  tool-write). CONSEGUENZA: il CORE diventa SWAPPABLE → SSM-core vs attention-core = ABLATION
  dentro l'architettura, NON un fork da decidere prima. NON scegliere "studente primario" ora.
  **OPZIONE 4 (mossa giusta secondo Opus):** costruire l'oggetto (slot latenti bounded +
  recurrent depth + tool-write fold), core intercambiabile, su un task CON PRESSIONE DI
  RITENZIONE (tabella rivelata incrementalmente OPPURE risposta che combina K risultati-tool
  ATTRAVERSO gli step → il baseline naive DEVE appendere/crescere), SSM-vs-attn = ablation.
  PROSSIMI (sequenza Opus): (1) costo-zero: classificare gli errori d1 SSM = SELEZIONE vs COPIA
  (se copia domina → verdetto invalido). (2) RIDISEGNARE il task con pressione di ritenzione
  (senza, nessuna architettura mostra il contributo). (3) esperimento decisivo: azione compatta
  + task con ritenzione + SSM-core vs attn-core nella stessa arch a slot, budget pari per depth.
  Cose fatte bene (Opus): A≠B è vera intuizione, vettorizzazione scan solida, istinto azione-
  compatta e rischio Q4 corretti. PENDENTE: decisione Valerio su come procedere.
- **2026-06-21 (#39) — STEP 1 FATTO: confound COPIA CONFERMATO, verdetto SSM RITIRATO.**
  /tmp/b1_erranalysis.py (depth 2-3, 20ep, categorie errore per profondità). A **d1 (un solo
  sito, ZERO selezione possibile)**: AR VALID **100%**, SSM VALID **33%** (COPY 43%, "SELECTION"
  24% = in realtà operatore +→− sbagliato = ancora riproduzione, MALFORMED 0%). Esempi d1 SSM:
  (+ 58 92)→(- 85 92) [58→85 trasposto], (+ 82 65)→(- 28 65), (- 86 60)→(- 68 60), (+ 52 22)→
  (- 52 22) [op flip]. d2/d3 SSM dominati da COPY (70%, 87%); AR copia perfetto, i suoi errori
  sono SELECTION (23% d2, 51% d3 = scelta multimodale/limite-depth, ma copia ok). CONCLUSIONE:
  l'SSM fallisce perché **NON RICOPIA TOKEN** (trasposizioni cifre + flip operatore = associative-
  recall, lit "Repeat After Me"/induction heads), NON perché non ragiona. Il verdetto #37 "SSM
  strutturalmente fuori" è ARTEFATTO del formato-copia → RITIRATO. Opus aveva ragione (Falla 1).
  → NON pivotare l'architettura su questi dati. PROSSIMO = STEP 2: ridisegnare il task con
  AZIONE COMPATTA (output = puntatore al sito, no copia di cifre) + PRESSIONE DI RITENZIONE
  (così il fold latente bounded guadagna qualcosa di misurabile vs baseline che appende).
- **2026-06-21 (#40) — STEP 2a FATTO: generatore "macchina a registri STREAMING" validato**
  (/tmp/srm_genprobe.py). Programma = stream istruzioni (lookup K→dst dal tool-tabella; op
  src1 src2→dst mod-p), le passate NON si rivedono; W=2-3 accumulatori seminati presto +
  aggiornati + fold finale → la risposta dipende da valori scritti PRESTO. N=20k, p=97, R=8
  registri, 20 simboli. Sanity TUTTI ok: [1] risposta uniforme (max-bin .012, 97/97); [2]
  decorrelazione (corr<.003 vs L/#lookup/W); [3] tool load-bearing (99.0% cambia con tabella
  nuova); [4] **RITENZIONE: baseline 'solo ultime-2/4 istruzioni' → 98.9%/99.1% sbagliato**
  (= DEVI trattenere il passato; era ciò che mancava a B1 markoviano); [5] stato bounded (max
  8 reg vivi, stream 7-28 medio 15.5). Il task ora esercita davvero il contributo (no-growth
  via fold vs baseline che appende). PROSSIMO: 2c architettura. BIVIO da decidere con Valerio:
  rappresentazione dei registri nello stato = (a) DISCRETA (register-file di value-token,
  tool scrive valori, robusto ma più vicino a NTM/meno nuovo) vs (b) LATENTE (slot vettoriali,
  il vero gap #2 del survey, NUOVO ma fragile — cfr fragilità latente steps 5-7). Reco:
  costruire prima (a) per de-rischiare pipeline + provare il vantaggio bounded-context, poi (b)
  come contributo vero. Append-baseline (contesto che cresce) = altro braccio del crossover.
- **2026-06-21 (#41) — STEP 2c avviato: esperimento ritenzione (associative-recall) con CORE
  SCAMBIABILE + testa di CLASSIFICAZIONE (isola ritenzione dal confound-copia).** /tmp/srm_exp1.py:
  stesso modello, core attn=APPEND (contesto pieno O(L²)) vs ssm=FOLD (stato bounded O(L)),
  1 token per valore (no copia cifre), testa lineare stato-finale→97 classi. Task: stream
  scritture rd<-v (chiavi RIPETUTE = registri sovrascritti → trova l'ULTIMA scrittura, non
  banale) + query rm. SMOKE (12ep): L=8 attn 84.6% / ssm 17.4% (pattern atteso attn≫ssm su
  recall, = lit induction heads); L=24 entrambi crollano (undertrain). Pipeline OK. NOTA
  STRATEGICA: attn-vs-ssm riconferma solo la lit (SSM debole su recall); il CONTRIBUTO richiede
  un BOUNDED che EGUAGLI l'append = core SLOT-ATTENTION/Perceiver (slot bounded + attenzione
  sugli slot, l'arch di Opus), 3° braccio da aggiungere. RUN PIENO in corso (PID 56218, log
  /tmp/srm_exp1.log, lengths 8-64, 30ep) per la curva crossover attn vs ssm. PROSSIMO: 3° core
  slot-attention (bounded+attn) → increment 2 (aritmetica/ops via tool, risultati nascosti) →
  (b) slot LATENTI (contributo). Patch ssm.py scan vettorizzato resta attiva (30/30 test).
- **2026-06-21/22 (#42) — increment-1 crossover + DIAGNOSI undertraining + 3° core slot.**
  Run pieno srm_exp1 (30ep/10k): APPEND(attn) 99.9/98.6/29.8/8.7% per L=8/16/32/64; FOLD(ssm)
  16.7/9.9/9.3/9.2%. NESSUN crossover pulito: attn crolla a L≥32, ssm scarso ovunque (anche
  L=8). Fig /tmp/crossover.png inviata. DIAGNOSI (/tmp/srm_diag_attn.py): attn @L=32 con 20k
  es/60ep → **98.8%** (vs 29.8% a 10k/30ep) → il crollo era **UNDERTRAINING**, task VALIDO,
  append = upper-bound pulito con budget. → costruito 3° core **SlotCore** (K=16 slot latenti
  bounded + cross-attn sui chunk + self-attn slot, ricorrente weight-tied, O(L·K); testa
  classificazione; 0.82M params; smoke CPU ok no-NaN) in /tmp/srm_exp2.py. RUN DECISIVO IN
  CORSO (PID 56680, log /tmp/srm_exp2.log, waiter ...): attn vs ssm vs slot @L=32, budget pari
  20k/55ep. DOMANDA: lo slot-core eguaglia il ~98.8% dell'append RESTANDO bounded (mentre ssm
  fallisce)? Se sì → contributo (bounded fatto bene = append) dimostrato → poi crossover su L
  per il vantaggio di costo, increment-2 (aritmetica via tool), (b) slot latenti. Autonomia OK
  da Valerio.
- **2026-06-22 (#43) — 3-way DECISIVO + slot fix: il BOUNDED non regge la LUNGHEZZA.**
  @L=32 budget pari (20k/55-60ep): **APPEND(attn) 99.1% · FOLD(ssm) 9.5% · FOLD(slot+attn) 5.5%**.
  Slot fallito → trovato difetto: mean-pool readout non condiziona sulla query → FIX: readout
  cross-attn query(token-reg interrogato)→slot. Con fix: **slot L=8 99.9% (risolve il caso
  facile!) ma L=32 6.2%** (ancora giù). Salto netto 99.9→6.2 = instabilità ottimizzazione su
  ricorrenza a molti chunk (8 chunk a L=32). QUADRO ROBUSTO: l'attenzione (append O(L²)) regge
  la lunghezza (99%); TUTTI i bounded (ssm, slot) funzionano a L=8 ma crollano a L=32. **Il
  costo del bounding è REALE a scala tiny.** STOP-RULE onorata: fermato il tweaking autonomo,
  riconsiderazione strategica con Valerio. OPZIONI: (A) spingere l'arch bounded (clip gradienti
  / Perceiver non-ricorrente / più compute, incerto); (B) studio empirico onesto del costo del
  bounding (molti risultati negativi solidi); (C) **caratterizzare il CONFINE** (phase diagram:
  a che lunghezza/dim-stato il bounded si rompe) = riformula il negativo in caratterizzazione
  positiva, achievable. Reco: C (+ confluisce in B). Paper = decisione di Valerio (Regola 8).
  Tutti gli script in /tmp (srm_exp1/2, srm_slot2, srm_genprobe). AR baseline ref invariata.
- **2026-06-22 (#44) — CHIUSURA: progetto fermato, NON è un contributo alla letteratura
  (decisione Valerio, condivisa).** Conclusione onesta: ciò che troviamo è riproduzione di
  risultati noti (attenzione > modelli a stato bounded sulla ritenzione, a scala tiny; SSM
  debole su copia/recall = induction heads; one-shot calc impossibile; latente fragile). Il
  "pezzo nuovo" (bounded fold che eguaglia append senza crescita di contesto) NON regge
  empiricamente a questa scala → niente paper, si chiude il push di ricerca. VALORE RESIDUO
  reale: (1) didattica/metodo (catena di confound smascherati, "misurare batte teorizzare");
  (2) **miglioramento codebase: scan SSM vettorizzato in ssm.py, 3.7× backward, 30/30 test** —
  resta utile; (3) risultati negativi puliti documentati (#31-43). Stato: working tree con
  patch ssm.py; script esperimenti in /tmp (scratch, persi al reboot se non migrati). Nessun
  processo attivo. Se si riprende un giorno: NON da qui sul toy; servirebbe un gap reale +
  benchmark standard (vedi RESUME.md/BIBLIO.md).
- **2026-06-23 (#45) — side-study UCM-transfer (autorizzato), CHIUSO NEGATIVO.** Domanda
  cross-progetto: il tool UCM del paper fly-casting (proiezione varianza-ensemble su
  Jacobiano di una task-variable: controlled 1-D vs uncontrolled N-D, ratio abundance/precision)
  si riporta alle NN? Pipeline: (1) lit search → UCM non applicato a pesi NN, ma il backbone è
  Fisher-sloppiness, già mainstream; (2) review Opus → in alta-D il ratio collassa sulla
  varianza-di-comportamento (= Laplace/churn); l'unica versione viva è un claim predittivo
  single-checkpoint, da uccidere con 1 esperimento. (3) Esperimento `experiments/ucm_transfer_study/`
  (AR 0.80M, 16 seed × 80 probe det/multi, 806s): predittore `s=‖∂V/∂θ‖²` vs target
  `Var_seeds(V)` = 0.92 (robusto), MA pareggiato dalla banale confidenza `‖V‖` (1 forward,
  0.926). **KILL = ridescrizione.** Lettura: l'UCM è strumento *dimensionale* — ha mordente
  quando i sottospazi sono comparabili (16-D flycast); in NN il null-space ~800k-D annega
  l'info direzionale, resta solo la difficoltà per-esempio (= confidenza). Le 3 quantità
  (confidenza, grad-norm, varianza cross-seed) sono un solo asse, costrette a coincidere dalla
  saturazione softmax. Porta socchiusa non testabile dal toy: regime di *disaccordo confidente*
  (alta var cross-seed + bassa incertezza singola). Record: `experiments/ucm_transfer_study/RESULTS.md`.
