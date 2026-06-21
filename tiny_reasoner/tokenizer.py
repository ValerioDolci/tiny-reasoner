"""Tokenizer per il dominio tiny-reasoner.

Scelta v0 (vedi NOTES): **char/digit-level**, NON un BPE pre-addestrato.
Motivi:
  - vocabolario minuscolo e interamente controllato (~24 token);
  - per l'aritmetica conviene **1 token = 1 cifra** (la tokenizzazione subword dei
    numeri è una nota fonte di errori aritmetici negli LLM);
  - un BPE da 50k token sarebbe assurdo su un modello da 1-5M param.

L'interfaccia ricalca le convenzioni HuggingFace (encode/decode/save/load) così da
poter innestare in futuro un tokenizer subword (libreria HF `tokenizers`) per la
fase "superficie linguistica", DIETRO LA STESSA API.

Token speciali: <pad> (batching), <mask> (realizzatore masked-parallel / diffusion),
<bos>, <eos>. NB: l'EOC del nostro formato è il carattere '.', un token normale.
"""
from abc import ABC, abstractmethod
import json
from typing import List, Sequence

SPECIALS = ["<pad>", "<mask>", "<bos>", "<eos>"]

# Charset canonico del dominio. Include '*' e '\n' anche quando testiamo solo +/-,
# così il vocabolario resta STABILE mentre si espandono operatori/struttura.
MATH_CHARSET = (
    list("0123456789")
    + ["+", "-", "*"]
    + ["(", ")", " ", ".", ";", "=", "\n"]
)


class Tokenizer(ABC):
    """Interfaccia comune (stile HF) — permette di sostituire il backend."""

    @abstractmethod
    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        ...

    @abstractmethod
    def decode(self, ids: Sequence[int], skip_special: bool = True) -> str:
        ...

    @property
    @abstractmethod
    def vocab_size(self) -> int:
        ...


class CharTokenizer(Tokenizer):
    """Tokenizer carattere-per-carattere su un charset fisso (o fit dai dati)."""

    def __init__(self, charset: Sequence[str] = None, specials: Sequence[str] = None):
        specials = list(specials) if specials is not None else list(SPECIALS)
        charset = list(charset) if charset is not None else list(MATH_CHARSET)
        # specials per primi (id stabili), poi i caratteri (dedup, ordine preservato)
        self.itos: List[str] = []
        self.stoi = {}
        for tok in list(specials) + list(charset):
            if tok not in self.stoi:
                self.stoi[tok] = len(self.itos)
                self.itos.append(tok)
        self.specials = set(specials)
        self.pad_id = self.stoi.get("<pad>")
        self.mask_id = self.stoi.get("<mask>")
        self.bos_id = self.stoi.get("<bos>")
        self.eos_id = self.stoi.get("<eos>")

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, text, add_bos=False, add_eos=False):
        ids = []
        if add_bos and self.bos_id is not None:
            ids.append(self.bos_id)
        for ch in text:
            idx = self.stoi.get(ch)
            if idx is None:
                raise KeyError(f"carattere fuori vocabolario: {ch!r}")
            ids.append(idx)
        if add_eos and self.eos_id is not None:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids, skip_special=True):
        out = []
        for i in ids:
            tok = self.itos[i]
            if skip_special and tok in self.specials:
                continue
            out.append(tok)
        return "".join(out)

    @classmethod
    def fit(cls, texts, specials=None):
        """Costruisce il charset raccogliendo i caratteri unici dai testi."""
        chars, seen = [], set()
        for txt in texts:
            for ch in txt:
                if ch not in seen:
                    seen.add(ch)
                    chars.append(ch)
        return cls(charset=chars, specials=specials)

    def save(self, path):
        with open(path, "w") as f:
            json.dump({"itos": self.itos, "specials": sorted(self.specials)},
                      f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            d = json.load(f)
        obj = cls.__new__(cls)
        obj.itos = list(d["itos"])
        obj.stoi = {t: i for i, t in enumerate(obj.itos)}
        obj.specials = set(d["specials"])
        obj.pad_id = obj.stoi.get("<pad>")
        obj.mask_id = obj.stoi.get("<mask>")
        obj.bos_id = obj.stoi.get("<bos>")
        obj.eos_id = obj.stoi.get("<eos>")
        return obj
