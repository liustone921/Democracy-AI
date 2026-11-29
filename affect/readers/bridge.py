"""T2n_V and T2s_A, T2's French bridges: LightGBM from a speech's supplied measures to the English T2 ridge's score.

The organisers compute the nrc_*, ctx_*, glove_* and en_* measures on an English translation of every speech and the
native_* ones on its original text, so a model learning T2 from them on English speeches reads French ones too. The
arousal bridge also reads the surface statistics of the printed text. Port of bridge.py, r2_bridge.py, night2.py.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import lightgbm as lgb
import numpy as np
import pandas as pd

from affect.core import SEED, Language, read_json, write_json
from affect.readers import Manifest, one_language_scores, write_manifest
from affect.readers.surface import NAMES, statistics

ENGLISH = ("nrc_", "ctx_", "glove_", "en_")  # measures of the English translation, nrc_no_hits included
NATIVE = "native_"  # measures of the original text
SURFACE = tuple(f"srf_{name}" for name in NAMES)
PARAMS = {
    "objective": "regression",
    "num_leaves": 63,
    "learning_rate": 0.05,
    "min_child_samples": 100,
    "feature_fraction": 0.7,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 10,
    "verbose": -1,
    "seed": SEED,
    "num_threads": 8,
}
ROWS = 200_000  # a seeded draw of the labelled English fit speeches
ROUNDS = 800


@dataclass(frozen=True)
class Recipe:
    """One bridge: the column it writes, the T2 column it learns, whether it reads the surface statistics."""

    column: str
    target: str
    surface: bool


VALENCE = Recipe("T2n_V", target="T2_V", surface=False)
AROUSAL = Recipe("T2s_A", target="T2_A", surface=True)


def feature_columns(columns: Sequence[str], surface: bool) -> list[str]:
    """A bridge's inputs in the frame's order: the English-text measures, the native ones, then the surface ones."""
    measures = [c for c in columns if c.startswith(ENGLISH)] + [c for c in columns if c.startswith(NATIVE)]
    return measures + (list(SURFACE) if surface else [])


def inputs(speeches: pd.DataFrame, features: Sequence[str]) -> pd.DataFrame:
    """The booster's float32 frame: the speeches' measures, and the uncapped surface statistics of `text_spoken`."""
    texts = speeches["text_spoken"].tolist()
    surface = pd.DataFrame(statistics(texts, cap=math.inf), index=speeches.index, columns=list(SURFACE))
    measures = [c for c in features if c not in SURFACE]
    return pd.concat([speeches[measures], surface], axis=1)[list(features)].astype(np.float32)


@dataclass(frozen=True, eq=False)
class Bridge:
    """A fitted bridge: the column it writes, its booster and the booster's input columns in order."""

    columns: tuple[str, ...]
    features: tuple[str, ...]
    booster: lgb.Booster

    def score(self, speeches: pd.DataFrame) -> pd.DataFrame:
        """French speeches' scores; English rows stay NaN, T2 reading their text directly."""

        def predictions(french: pd.DataFrame) -> np.ndarray:
            return np.asarray(self.booster.predict(inputs(french, self.features)))[:, None]

        return one_language_scores(speeches, Language.FRENCH, self.columns, predictions)

    def save(self, folder: Path) -> None:
        """features.json (the input columns), booster.txt (LightGBM's model text), then reader.json."""
        folder.mkdir(parents=True, exist_ok=True)
        write_json(folder / "features.json", list(self.features))
        self.booster.save_model(folder / "booster.txt")
        write_manifest(folder, self)

    @classmethod
    def load(cls, folder: Path) -> Self:
        """The bridge saved in `folder`."""
        features = tuple(read_json(folder / "features.json"))
        return cls(Manifest.read(folder).columns, features, lgb.Booster(model_file=folder / "booster.txt"))


def train(speeches: pd.DataFrame, target: np.ndarray, recipe: Recipe) -> Bridge:
    """Fits a bridge on English fit speeches, `target` being T2's score of each (the column `recipe.target`)."""
    features = feature_columns(speeches.columns, recipe.surface)
    labelled = np.flatnonzero(~np.isnan(target))
    rows = np.random.default_rng(SEED).choice(labelled, min(ROWS, len(labelled)), replace=False)
    data = lgb.Dataset(inputs(speeches.iloc[rows], features), target[rows])
    return Bridge((recipe.column,), tuple(features), lgb.train(PARAMS, data, ROUNDS))
