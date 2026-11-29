"""The pretraining documents of one language, the byte-level BPE tokenizer trained on them, and their packing.

FIT (today's encoders): the fit speeches of the language's chambers, first row per validation_group_key, then the
texts (never the ratings) of the public human-rated sets. WIDE also reads holdout_time, dev outside dev_unseen and
Europarl. Neither ever reads dev_unseen's or the test's text.
"""

from __future__ import annotations

from collections.abc import Iterator
from enum import StrEnum
from pathlib import Path

import numpy as np
import pandas as pd
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

from affect import ratings
from affect.core import Language, languages
from affect.encoder.model import BOS, EOS, SPECIAL
from affect.paths import PUBLIC
from affect.speeches import Split, load_split
from affect.text import chunks

COLUMNS = ["id", "source", "validation_group_key", "text_spoken"]


class Corpus(StrEnum):
    """FIT: today's encoders' corpus; WIDE: also holdout_time, dev outside dev_unseen and Europarl."""

    FIT = "fit"
    WIDE = "wide"


def readable_speeches() -> pd.DataFrame:
    """fit, holdout_time and dev outside dev_unseen, in that order: every labelled speech a model may read."""
    unseen = set(load_split(Split.UNSEEN).id)
    dev = load_split(Split.DEV)
    parts = [load_split(Split.FIT), load_split(Split.HOLDOUT), dev[~dev.id.isin(unseen)]]
    return pd.concat([part[COLUMNS] for part in parts], ignore_index=True)


def documents(language: Language, corpus: Corpus, limit: int = 0) -> list[str]:
    """The corpus's documents in one language: speeches first, then the rated texts, then Europarl (WIDE only).

    `limit` keeps the first N speeches and nothing else (a smoke run).
    """
    frame = readable_speeches() if corpus == Corpus.WIDE else load_split(Split.FIT)[COLUMNS]
    keep = ~frame.validation_group_key.duplicated().to_numpy() & (languages(frame.source) == language)
    spoken = list(frame.text_spoken.to_numpy()[keep])
    if limit:
        return spoken[:limit]
    return spoken + rated_texts(language) + (europarl(language) if corpus == Corpus.WIDE else [])


def rated_texts(language: Language) -> list[str]:
    """Texts of the human-rated sets in one language, for unsupervised use only.

    French: Cochrane's French originals and IDEST's French stories. English: EmoBank, Facebook-VA, ParlaSent EN
    (train and test), Cochrane's English text of every snippet and IDEST's English versions.
    """
    cochrane = list(ratings.cochrane(PUBLIC, language).text)
    idest = list(ratings.idest(PUBLIC, language).text)
    if language == Language.FRENCH:
        return cochrane + idest
    parlasent = list(ratings.parlasent(PUBLIC).text) + list(ratings.parlasent_test(PUBLIC).text)
    out = list(ratings.human_sets(PUBLIC).text) + parlasent + cochrane + idest
    return [t for t in out if isinstance(t, str) and t.strip()]


def europarl(language: Language, words: int = 150) -> list[str]:
    """European Parliament proceedings 1996-2011 (Europarl v7 fr-en, Koehn 2005) in passages of about `words` words.

    Consecutive lines, in debate order, are joined; empty, markup and letterless lines are dropped.
    """
    return chunks(_lines(sorted((PUBLIC / "europarl").rglob(f"*.{language.value}"), key=Path.as_posix)), words)


def _lines(files: list[Path]) -> Iterator[str]:
    """Every line of the files in order, stripped, except the empty, markup and letterless ones."""
    for file in files:
        with file.open(encoding="utf-8", errors="replace") as lines:
            for raw in lines:
                line = raw.strip()
                if line and not line.startswith("<") and any(ch.isalpha() for ch in line):
                    yield line


def train_tokenizer(texts: list[str], vocab: int) -> Tokenizer:
    """Byte-level BPE (NFC, a prefix space) of `vocab` tokens, the five special tokens first, pairs seen twice."""
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.normalizer = normalizers.NFC()
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab,
        min_frequency=2,
        special_tokens=list(SPECIAL),
        show_progress=False,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train_from_iterator(texts, trainer=trainer)
    return tokenizer


def pack(texts: list[str], tokenizer: Tokenizer, length: int) -> np.ndarray:
    """uint16 rows of `length` tokens cut end to end from every document as <s> ids </s>, the partial tail dropped."""
    parts = [
        np.array([BOS, *e.ids, EOS], np.uint16)
        for i in range(0, len(texts), 10_000)
        for e in tokenizer.encode_batch(texts[i : i + 10_000])
    ]
    flat = np.concatenate(parts)
    return flat[: len(flat) // length * length].reshape(-1, length)
