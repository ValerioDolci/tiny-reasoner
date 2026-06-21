# tiny-reasoner — Sintesi dei risultati

Micro-laboratorio per studiare **come generare un passo di ragionamento**, costruito da
zero in locale (Mac M4, PyTorch+MPS). Tutto storicizzato in git (8 step) e in `NOTES.md`.

---

## 1. Il task

**Ridurre espressioni aritmetiche in notazione prefissa, un passo alla volta, con ordine
di riduzione LIBERO.**

- Stato: es. `(+ (- 3 15) (- 15 20))`. Un passo sceglie una sottoespressione riducibile
  `(op num num)`, la calcola e la sostituisce.
- **Perché questo task**: è *controllato* (la verità a terra la genera il codice) e
  l'ordine libero crea **MULTIMODALITÀ** — da uno stato ci sono più passi validi. È lì la
  cosa interessante: dove i diversi modi di generare si comportano diversamente.
- v0: solo interi, `+` e `-`, profondità 2 (~3 passi per problema). Tokenizer
  char-level (1 token = 1 cifra, vocab 24).

### Due scelte di rappresentazione decisive
1. **Contesto markoviano**: il task è memoryless → diamo solo lo *stato corrente*, non la
   storia. Sequenze corte → training ~30× più veloce (135s → ~4s/epoca).
2. **Formato EDIT** (vs "state-rewrite"): il modello produce SOLO la decisione
   (`(- 15 20)`), il CODICE calcola e sostituisce. Questo ha **sbloccato tutto** (vedi 3.1).

---

## 2. Modelli e dimensioni provate

Stesso backbone Transformer (`d_model=128, 4 layer, 4 head`, ~**0.85M** param) per i tre
realizzatori discreti; cambia solo *come* generano il passo:

| modello | come genera | idea |
|---|---|---|
| **one-shot** | tutto il passo in un colpo, posizioni indipendenti (parallelo) | baseline cieca |
| **diffusion** | parallelo ITERATIVo (MaskGIT: predice, tiene i sicuri, ri-maschera) | coordinazione iterativa |
| **AR** | un token alla volta, causale (sequenziale) | commit coerente |

Altri assi provati:
- **Scaling**: small **0.85M** (d128/4L) vs medium **4.77M** (d256/6L).
- **Tool-use**: calcolatrice (codice) + harness *genera-verifica-riprova* + sampling.
- **Core ricorsivo**: blocco 2-layer iterato R volte (weight-tied), **0.41M** param.
- **Via latente**: autoencoder stato↔z (d_latent 64); transizione z→z' (MSE, poi DDPM);
  variante **VQ** (latente discreto, product-quantization M=8 codici × K=64).

---

## 3. Risultati

### 3.1 Il formato conta enormemente (il confound della copia)
Col formato "state-rewrite" (il modello riscrive tutto lo stato a ogni passo) **tutti** i
modelli stavano al **2–6%**. Causa (trovata con peer-review): quel formato è ~80%
*ricopiatura* dello stato, e la sostituzione cambia lunghezza → la predizione parallela
non può fare una copia a lunghezza variabile. **Stavamo misurando "sa fotocopiare", non
"sa ragionare".** Col formato EDIT la validità è schizzata **6% → 77%**.

> **Lezione #1**: un confound nella rappresentazione può nascondere completamente il
> fenomeno. Sistemare il task PRIMA di concludere.

### 3.2 Multimodalità: il discriminatore (formato edit, 3 seed)
Validità della riduzione, divisa per numero di scelte valide:

| modello | 1 sito (deterministico) | 2 siti (MULTIMODALE) |
|---|---|---|
| one-shot | 100% | **29%** |
| diffusion | 88% | **56%** |
| AR | 100% | **68%** |

- **One-shot crolla sul multimodale (29%)**: mescola le due opzioni valide → output
  invalido (*mode-blending*). Stabile su 3 seed.
- **AR ≈ diffusion** (~60–68%): entrambi *committano* a una scelta. (Il "AR nettamente
  meglio" iniziale era dentro il rumore-seed: il dato robusto è *one-shot peggio*.)

> **Lezione #2**: la generazione sequenziale/coordinata batte quella parallela-cieca
> sulla multimodalità (eco del "Flexibility Trap"), ma in modo sfumato.

### 3.3 Tool-use + verify-retry: l'affidabilità (final-answer end-to-end)
La calcolatrice è codice → **i calcoli sono 100% per costruzione**. Il modello sceglie
solo il passo; un verificatore (tool) controlla; se invalido, si ri-prova.

| modello | retry=1 | retry=2 | retry=4 | retry=8 |
|---|---|---|---|---|
| one-shot | 29% | 32% | 45% | 60% |
| diffusion | 36% | 46% | 50% | 56% |
| AR | 61% | 75% | 88% | **94%** |

> **Lezione #3**: la decomposizione neuro-simbolica (modello propone / tool calcola e
> verifica / retry) porta l'AR al **94%** end-to-end. È la via al "100% corretto e utile",
> e NON serve un modello più grande.

### 3.4 Scaling (0.85M → 4.77M, formato edit)
Rendimento **decrescente**: 6× parametri → solo **~+7 punti**. Sul task pulito il collo è
l'*approccio* di generazione, non la capacità. (Diverso sul formato-copia, dove la
capacità aiutava la fotocopiatura: 6%→63%.)

> **Lezione #4**: scalare serve a *validare*, non a *scoprire*. Il one-shot resta limitato
> *strutturalmente* dal mode-blending anche a 4.77M.

### 3.5 Via latente — continuo e VQ (le sorprese)
| transizione | recon stati nuovi | 1 sito | 2 siti |
|---|---|---|---|
| AE **continuo** + MSE | 93% | 32% | 0% |
| AE continuo + **diffusion (DDPM)** | 93% | 0% | 0% |
| AE **VQ discreto** + transizione codici | **21%** | 5% | 0% |

- **MSE continuo**: il multimodale crolla (0%) = *regression-to-mean* (media i due z
  validi → decode di nessuno dei due). E anche il deterministico è basso (32%) →
  **fragilità**: il decoder continuo è ipersensibile a piccoli errori in z.
- **Diffusion-in-latent**: 0% ovunque — il sampling produce z' nella regione giusta ma
  non abbastanza preciso per il decoder fragile.
- **VQ discreto**: memorizza il train (overfit 40/40) ma **non generalizza** (21%) — i
  codici discreti non interpolano.

> **Lezione #5**: tensione vera del latent reasoning. Continuo = *generalizza ma fragile*;
> discreto = *robusto ma non generalizza*. Nessuno dei due, nel nostro setup, batte il
> sistema discreto-a-token + tool (~94%). Conferma perché la letteratura lo trova difficile.

### 3.6 Core ricorsivo (recurrent-depth) — il successo
Blocco 2-layer iterato R volte (weight-tied), **0.41M param (metà dell'AR)**. Validità al
variare di R a *test-time*:

| test-R | 1 sito | 2 siti |
|---|---|---|
| 1 | 54% | 28% |
| **2** | 100% | **63%** |
| 4 | 100% | 61% |
| 8 | 98% | 58% |

> **Lezione #6**: iterare *aiuta molto* (R=1→R=2: 28→63%) = test-time compute confermato;
> ed è **parameter-efficient** (metà params, matcha l'AR). L'intuizione del core ricorsivo
> è validata. Plateau a R=2 (su task facile); non *batte* l'AR (~63 vs 68): il tetto
> multimodale ~60–68% sembra del task/approccio.

---

## 4. Lezioni (in breve)
1. **La rappresentazione/formato domina** — un confound può nascondere tutto.
2. **Sequenziale/coordinato > parallelo-cieco** sulla multimodalità (Flexibility Trap, sfumato).
3. **Neuro-simbolico = affidabilità**: modello propone, tool calcola/verifica, retry → ~94%, 100% sui calcoli. La via al "utile".
4. **Scaling non è la leva** sul task pulito: bottleneck = approccio.
5. **Latent reasoning è difficile**: continuo fragile / discreto non generalizza; non batte il discreto+tool.
6. **Recurrent depth funziona ed è efficiente**: test-time compute, idea del core ricorsivo validata.
7. **Meta-lezione**: *misurare batte teorizzare*. Più volte previsioni sicure (nostre, del revisore, della letteratura applicata a naso) erano sbagliate finché non misurate.

## 5. Direzioni aperte
- **depth 3–4**: stressare il core ricorsivo (dove R alto dovrebbe contare) e il tetto multimodale.
- **task vero** (oltre l'aritmetica giocattolo) per rendere il sistema neuro-simbolico utile.
- **VQ con più dati / codebook EMA**: la generalizzazione 21% recupera?
- **Coconut** (non-decodificare-mid): l'unica via latente non ancora testata.
- **dLLM**: una diffusion discreta battle-tested al posto di quella fatta a mano.

## Appendice — gli 8 step (git)
1. multimodalità (one-shot/diffusion/AR, formato edit) · 2. tool-use (calcolatrice+verify+retry) ·
3. scaling · 4. autoencoder latente · 5. transizione MSE + test multimodalità ·
6. diffusion-in-latent · 7. VQ discreto · 8. core ricorsivo.
