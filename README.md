# tiny-reasoner

Micro-laboratorio per costruire **da zero** modellini di ragionamento piccoli (~0.3–1M
parametri) su un Mac M4 (PyTorch + MPS), e testare ipotesi architetturali con esperimenti
controllati (generatori procedurali, ground-truth al 100%, una metrica per esperimento).

> **Stato: progetto CHIUSO — studio onesto a esito negativo.**
> L'idea esplorata ("modello a **stato/contesto bounded** + **tool ripiegato in-loop** che
> eguaglia l'attenzione full-context senza far crescere il contesto") **non regge a scala tiny**:
> l'attenzione (contesto pieno, O(L²)) gestisce la ritenzione su stream lunghi, mentre tutti i
> modelli a stato bounded (SSM diagonale, slot-attention) funzionano a stream corti ma crollano
> già a lunghezze moderate. È in larga parte **riproduzione di risultati noti** (debolezza degli
> SSM su copia/associative-recall; impossibilità del calcolo esatto multi-step "one-shot";
> fragilità del latente). Niente paper — ma il percorso è documentato per intero.

## Risultati principali (sintesi)
- **La rappresentazione/formato domina**: un confound (la *copia* dello stato) nascondeva
  completamente il fenomeno; sistemato il formato, la validità è passata dal ~6% al ~77%.
- **Neuro-simbolico = affidabilità**: il modello propone un passo, un *tool* deterministico
  calcola e verifica, si riprova → ~94% end-to-end, 100% sui calcoli (vs one-shot ≈ caso).
- **Il "costo del bounding" è reale a scala tiny**: append (attenzione) ~99% sulla ritenzione
  a L=32; modelli bounded ~100% a L=8 ma crollano a L=32.
- **Risultato collaterale utile (resta in produzione)**: scan dell'SSM **vettorizzato**
  (Hillis-Steele) in [`tiny_reasoner/model/ssm.py`](tiny_reasoner/model/ssm.py) — output
  identico al loop (errore ~1e-7), **backward ~3.7× più veloce**, 30/30 test passano.

## Dove leggere
- **[`FINDINGS.md`](FINDINGS.md)** — sintesi strutturata dei risultati.
- **[`NOTES.md`](NOTES.md)** — log decisionale cronologico completo (il "perché" di ogni scelta).
- **[`experiments/register_machine_study/`](experiments/register_machine_study/)** — lo studio
  finale (negativo) con un README che mappa *script → risultato*.
- `BIBLIO.md` — lit-review della direzione esplorata.

## Struttura
```
tiny_reasoner/      package (modelli, generatore, tool, encoding, eval)
experiments/        esperimenti storicizzati (step1..step11 + register_machine_study/)
tests/              suite di test (30, tutti verdi)
```

## Esecuzione
```bash
python3 -m pytest tests/ -q
python3 experiments/register_machine_study/srm_genprobe.py   # generatore + sanity (no GPU)
```

## Note
Documentazione e log sono in **italiano** (diario di lavoro). Licenza/uso: progetto personale
di ricerca esplorativa, condiviso come traccia pubblica del lavoro svolto.
