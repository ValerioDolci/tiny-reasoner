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
- **2026-06-21**: cartella creata + `NOTES.md` con la visione architetturale e il
  menu esperimenti. Fase **DESIGN**, nessun codice. Prossimo passo: Valerio
  sceglie il primo task/esperimento e il regime (soft-call vs discrete-call).
