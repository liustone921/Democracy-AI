"""The from-scratch encoder: Config, the rotary pre-LN Block, Encoder (the GPT-BERT LM), Regressor, passage scoring.

Module and weight names match the legacy checkpoints (nn_pretrain.Encoder, nn_finetune.Regressor), so their state
dicts load unchanged. A speech scores the word-weighted mean of its passages of about 64 words, each distinct passage
scored once: chair formulas repeat (a fifth of French test passages). A folder holds config.json, tokenizer.json and
torch state dicts only, which load with weights_only=True.
"""

from __future__ import annotations

import math
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from torch import Tensor, nn

from affect.core import read_json
from affect.text import chunks

SPECIAL = ("<pad>", "<s>", "</s>", "<mask>", "<unk>")
PAD, BOS, EOS, MASK = 0, 1, 2, 3
PASSAGE_WORDS = 64
SENTENCE_END = re.compile(r"(?<=[.!?;:])\s+")
PRETRAINING_BF16 = frozenset({"cuda", "mps"})  # nn_pretrain ran bf16 autocast on every accelerator
FINETUNING_BF16 = frozenset({"mps"})  # nn_finetune ran it on mps only: float32 on cuda and cpu


@dataclass(frozen=True)
class Config:
    """Today's encoder shape: 16,384 BPE tokens, 8 blocks of width 384 with 6 heads, 128 positions (20.5M weights)."""

    vocab: int = 16384
    width: int = 384
    layers: int = 8
    heads: int = 6
    ff: int = 1536
    max_len: int = 128
    dropout: float = 0.1


def rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotary position embedding on the last dimension, half-split convention."""
    a, b = x.chunk(2, -1)
    return torch.cat([a * cos - b * sin, a * sin + b * cos], -1)


class Block(nn.Module):
    """Pre-LN transformer block: rotary self-attention under a boolean mask, then a GELU feed-forward."""

    def __init__(self, c: Config) -> None:
        super().__init__()
        self.heads, self.dropout = c.heads, c.dropout
        self.ln1, self.ln2 = nn.LayerNorm(c.width), nn.LayerNorm(c.width)
        self.qkv, self.out = nn.Linear(c.width, 3 * c.width, bias=False), nn.Linear(c.width, c.width, bias=False)
        self.ff = nn.Sequential(nn.Linear(c.width, c.ff), nn.GELU(), nn.Linear(c.ff, c.width))
        self.drop = nn.Dropout(c.dropout)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor, mask: Tensor) -> Tensor:
        """`mask` is True where a query may read a key, broadcast to (batch, heads, query, key)."""
        b, t, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.dropout if self.training else 0.0)
        x = x + self.drop(self.out(a.transpose(1, 2).reshape(b, t, d)))
        return x + self.drop(self.ff(self.ln2(x)))


class Encoder(nn.Module):
    """Token embeddings, rotary blocks, a final LayerNorm, and an LM head tied to the embeddings."""

    def __init__(self, c: Config) -> None:
        super().__init__()
        self.config = c
        self.emb = nn.Embedding(c.vocab, c.width)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        self.ln = nn.LayerNorm(c.width)
        self.bias = nn.Parameter(torch.zeros(c.vocab))
        half = c.width // c.heads // 2
        angle = torch.outer(torch.arange(c.max_len).float(), 10000.0 ** (-torch.arange(half).float() / half))
        self.register_buffer("cos", angle.cos(), persistent=False)
        self.register_buffer("sin", angle.sin(), persistent=False)
        self.apply(self._init)
        for block in self.blocks:
            for p in (block.out.weight, block.ff[2].weight):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * c.layers))

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def hidden(self, ids: Tensor, mask: Tensor) -> Tensor:
        """Final states (batch, tokens, width) under an attention mask True where a query may read a key."""
        t = ids.shape[1]
        x = self.emb(ids)
        for block in self.blocks:
            x = block(x, self.cos[:t], self.sin[:t], mask)
        return self.ln(x)

    def forward(self, ids: Tensor, targets: Tensor, doc: Tensor, causal: bool) -> Tensor:
        """Mean cross-entropy of the shifted predictions, -100 targets ignored.

        `doc` (batch, tokens) numbers the speeches packed in a row: attention stays inside one speech
        (block-diagonal mask), lower-triangular too on a causal step.
        """
        t = ids.shape[1]
        mask = doc[:, :, None] == doc[:, None, :]
        if causal:
            mask = mask & torch.ones(t, t, dtype=torch.bool, device=ids.device).tril()
        logits = self.hidden(ids, mask[:, None]) @ self.emb.weight.T + self.bias
        return F.cross_entropy(logits.float().view(-1, logits.shape[-1]), targets.view(-1), ignore_index=-100)


class Regressor(nn.Module):
    """Encoder states mean-pooled over real tokens, then a linear head to (V, A)."""

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.enc = Encoder(config)
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(config.width, 2)

    def forward(self, ids: Tensor, pad: Tensor) -> Tensor:
        """(batch, 2) scores, V then A; `pad` is True on real tokens."""
        h = self.enc.hidden(ids, pad[:, None, None, :])
        m = pad.unsqueeze(-1).to(h.dtype)
        return self.head(self.drop((h * m).sum(1) / m.sum(1)))


def default_device() -> torch.device:
    """cuda, then mps, then cpu; AFFECT_DEVICE names one instead (cpu while the GPU trains, or for exact scores)."""
    if name := os.environ.get("AFFECT_DEVICE"):
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def mixed_precision(device: torch.device, kinds: frozenset[str]) -> torch.autocast:
    """bf16 autocast on the device kinds the legacy ran it on (PRETRAINING_BF16 or FINETUNING_BF16), off elsewhere."""
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type in kinds)


def split_passages(text: str, size: int = PASSAGE_WORDS) -> list[str]:
    """A speech cut at sentence ends into passages of about `size` words; the whole text when short or size is 0."""
    if size == 0 or len(text.split()) <= size:
        return [text]
    return chunks(SENTENCE_END.split(text), size)


def passages(texts: Sequence[str], size: int = PASSAGE_WORDS) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Every passage of every text, with its owner's index and its word weight (at least 1)."""
    out, owner, weight = [], [], []
    for i, text in enumerate(texts):
        for passage in split_passages(text or "", size):
            out.append(passage)
            owner.append(i)
            weight.append(max(len(passage.split()), 1))
    return out, np.array(owner, dtype=np.int64), np.array(weight, dtype=float)


def encode(tokenizer: Tokenizer, texts: list[str], max_len: int) -> list[list[int]]:
    """<s> ids </s> of each text, the ids cut so the sequence fits max_len."""
    return [[BOS, *e.ids[: max_len - 2], EOS] for e in tokenizer.encode_batch(texts)]


def collate(seqs: list[list[int]], device: torch.device) -> tuple[Tensor, Tensor]:
    """A padded batch of ids and its mask, True on real tokens."""
    ids = torch.full((len(seqs), max(len(s) for s in seqs)), PAD, dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s)
    return ids.to(device), (ids != PAD).to(device)


@torch.inference_mode()
def scores(
    model: Regressor, tokenizer: Tokenizer, texts: Sequence[str], device: torch.device, size: int = PASSAGE_WORDS
) -> np.ndarray:
    """(len(texts), 2) word-weighted means of passage scores, V then A.

    Each distinct passage is scored once, in batches of 256 sorted by length (stable, so every platform batches
    alike) to pad little.
    """
    model.eval()
    found, owner, weight = passages(texts, size)
    index: dict[str, int] = {}
    inverse = np.fromiter((index.setdefault(p, len(index)) for p in found), np.int64, len(found))
    seqs = encode(tokenizer, list(index), model.enc.config.max_len)
    order = np.argsort([len(s) for s in seqs], kind="stable")
    distinct = np.zeros((len(seqs), 2))
    for i in range(0, len(order), 256):
        idx = order[i : i + 256]
        with mixed_precision(device, FINETUNING_BF16):
            distinct[idx] = model(*collate([seqs[j] for j in idx], device)).float().cpu().numpy()
    pred = distinct[inverse]
    total = np.bincount(owner, weight, len(texts))
    return np.column_stack([np.bincount(owner, pred[:, k] * weight, len(texts)) / total for k in range(2)])


def read_config(folder: Path) -> Config:
    """The model shape a folder's config.json records under "model"."""
    return Config(**read_json(folder / "config.json")["model"])


def read_tokenizer(folder: Path) -> Tokenizer:
    """The byte-level BPE tokenizer a folder holds as tokenizer.json."""
    return Tokenizer.from_file(str(folder / "tokenizer.json"))
