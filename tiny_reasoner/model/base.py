"""Interfaccia astratta dei realizzatori di chunk.

Contratto comune lungo la roadmap: oneshot -> diffusion -> core ricorsivo ->
tool-calling. Tutti implementano:
  - ``forward(input_ids, attn_mask) -> logits`` sui ``chunk_len`` token del blocco;
  - ``realize(contexts, device) -> List[List[int]]`` (generazione del chunk).
"""
from abc import ABC, abstractmethod

import torch.nn as nn


class ChunkRealizer(nn.Module, ABC):
    @abstractmethod
    def forward(self, input_ids, attn_mask):
        ...

    @abstractmethod
    def realize(self, contexts, device):
        ...
