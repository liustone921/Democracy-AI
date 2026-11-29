"""What a fine-tune learns and how: the recipes, the loss, a run's settings, today's shipped encoders, the labels.

Imports no torch, so that train.py's parent process reads SHIPPED and spawns each step with torch in it alone. The
French pseudo labels are a frozen training input of record, checked by SHA-256 (finetune.py trains on them).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import pandas as pd

from affect.core import Language

LABELS = Path("inputs") / "pseudo_labels_fr.parquet"  # under $AFFECT_ARTIFACTS, written by the legacy export
LABELS_SHA256 = "37eaf132118fbf95778fe66bbd80498fb99650c246af64f3c3ae72fc40d08f7b"  # legacy pseudo_fr_n2mix.parquet


class Recipe(StrEnum):
    """What the regressor learns: human ratings in English, pseudo labels of our speeches, French ratings."""

    HUMAN = "human"
    PSEUDO = "pseudo"
    FRENCH = "french"


class Loss(StrEnum):
    """What the squared error compares to a text's targets: one passage's score, or the speech's mean passage score."""

    PASSAGE = "passage"
    SPEECH = "speech"


@dataclass(frozen=True)
class Settings:
    """A fine-tuning run: the legacy nn_finetune defaults, the recipe's options and the reports it writes."""

    recipe: Recipe
    epochs: int = 4
    batch: int = 32
    lr: float = 1e-4  # the head learns 10 times faster
    holdout: float = 0.1  # grouped share kept out to pick the best epoch
    cap: int = 4  # passages per text, 0 for all: drawn once (passage loss) or at every step (speech loss)
    loss: Loss = Loss.PASSAGE
    max_steps: int = 0  # optimizer steps per fit (a smoke run)
    seed_offset: int = 0  # 1 for a second seed
    cochrane: int = 0  # human, french: Cochrane's training snippets, repeated this many times (french: at least once)
    parlasent: bool = False  # human: ParlaSent EN's training sentences, valence only (the loss masks arousal)
    aligned: bool = False  # french: the English speakers' snippets in the official French Hansard too
    cv: bool = False  # report 5-fold out-of-fold r per axis and stratum
    speaker_cv: bool = False  # report the 5-fold CV over Cochrane's speakers that picks the Cochrane weight


@dataclass(frozen=True)
class ShippedEncoder:
    """One encoder reader of today's model: its columns, language, pretraining folder and fine-tuning settings."""

    columns: tuple[str, str]
    language: Language
    pretrained: str  # the folder under $AFFECT_ARTIFACTS/pretrained it starts from
    settings: Settings


SHIPPED = {  # reader folder: today's NF (ft_fr_pseudo), NN (ft_en_human), NFpbag (ft_fr_pbag_s1)
    "encoder_fr": ShippedEncoder(("NF_V", "NF_A"), Language.FRENCH, "fr", Settings(Recipe.PSEUDO, epochs=1, cap=1)),
    "encoder_en": ShippedEncoder(("NN_V", "NN_A"), Language.ENGLISH, "en", Settings(Recipe.HUMAN, cv=True)),
    "encoder_fr_bag": ShippedEncoder(
        ("NFpbag_V", "NFpbag_A"), Language.FRENCH, "fr_wide", Settings(Recipe.PSEUDO, epochs=1, cap=8, loss=Loss.SPEECH)
    ),
}


def pseudo_labels(artifacts: Path) -> pd.DataFrame:
    """The French encoders' pseudo targets of record (id, target_V, target_A), refused unless their SHA-256 matches.

    They are the legacy n2_mix blend's French z scores, frozen: no code that made them survives (README.md).
    """
    path = artifacts / LABELS
    found = hashlib.sha256(path.read_bytes()).hexdigest()
    if found != LABELS_SHA256:
        raise ValueError(f"{path} has SHA-256 {found}, not the labels of record {LABELS_SHA256}")
    return pd.read_parquet(path, columns=["id", "target_V", "target_A"])
