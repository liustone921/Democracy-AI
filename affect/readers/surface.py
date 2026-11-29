"""S_V, S_A: surface statistics of the printed text (punctuation, capitals, length), mapped to V and A by a ridge.

The ridge is trained on EmoBank and Facebook-VA ratings only. Rated sentences and speeches get the same statistics, so
a French speech is read as printed, exclamations included, with no translation. Port of `r2comp.surface` and
`r2comp.Surface`: the log word count capped at 60 words, sklearn's standardisation in float32, z clipped to [-6, 6].
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from affect.core import Axis
from affect.readers import write_manifest
from affect.text import WORD

SENTENCE = re.compile(r"[^.!?…]+[.!?…]*")
REPEATED = re.compile(r"[!?]{2,}")
NAMES = (
    "log_words",
    "mean_word_len",
    "excl_sent",
    "quest_sent",
    "ellipsis",
    "excl_per_word",
    "quest_per_word",
    "caps_words",
    "digit_frac",
    "repeat_punct",
    "quote_frac",
    "comma_per_word",
    "short",
    "ends_excl",
    "ends_quest",
)
ALPHA = 10.0
CLIP_WORDS = 60


def _row(text: str) -> list[float]:
    """The 15 statistics of one text, in NAMES order."""
    w = WORD.findall(text)
    n = max(len(w), 1)
    sentences = [s for s in SENTENCE.findall(text) if s.strip()] or [text]
    ns = len(sentences)
    stripped = text.rstrip()
    return [
        np.log1p(len(w)),
        np.mean([len(x) for x in w]) if w else 0.0,
        sum(s.rstrip().endswith("!") for s in sentences) / ns,
        sum(s.rstrip().endswith("?") for s in sentences) / ns,
        (text.count("...") + text.count("…")) / n,
        text.count("!") / n,
        text.count("?") / n,
        sum(x.isupper() and len(x) > 1 for x in w) / n,
        sum(c.isdigit() for c in text) / max(len(text), 1),
        len(REPEATED.findall(text)) / n,
        (text.count('"') + text.count("«") + text.count("“")) / max(len(text), 1) * 100,
        text.count(",") / n,
        float(len(w) <= 5),
        float(stripped.endswith("!")),
        float(stripped.endswith("?")),
    ]


def statistics(texts: Sequence[str], cap: float) -> np.ndarray:
    """Float32 matrix of the surface statistics, one row per text, the log word count capped at `cap`."""
    matrix = np.array([_row(t) for t in texts], np.float32).reshape(-1, len(NAMES))
    matrix[:, 0] = np.minimum(matrix[:, 0], cap)
    return matrix


@dataclass(frozen=True, eq=False)
class SurfaceReader:
    """The fitted standardisation and one ridge per axis; scores every speech, either language."""

    columns = ("S_V", "S_A")
    cap: float
    mean: np.ndarray
    scale: np.ndarray
    coef: dict[Axis, np.ndarray]
    intercept: dict[Axis, np.ndarray]

    def score(self, speeches: pd.DataFrame) -> pd.DataFrame:
        """S_V and S_A of each speech's `text_spoken`, row by row."""
        x = statistics(speeches["text_spoken"].to_numpy(object), self.cap)
        z = np.clip((x - self.mean.astype(x.dtype)) / self.scale.astype(x.dtype), -6, 6)
        return pd.DataFrame({f"S_{a.value}": z @ self.coef[a] + self.intercept[a] for a in Axis}, index=speeches.index)

    def save(self, folder: Path) -> None:
        """surface.npz with every fitted array in its own dtype, and reader.json."""
        folder.mkdir(parents=True, exist_ok=True)
        np.savez(
            folder / "surface.npz",
            cap=np.float64(self.cap),
            mean=self.mean,
            scale=self.scale,
            **{f"coef_{a.value}": self.coef[a] for a in Axis},
            **{f"intercept_{a.value}": self.intercept[a] for a in Axis},
        )
        write_manifest(folder, self)

    @classmethod
    def load(cls, folder: Path) -> Self:
        """The reader saved in `folder`."""
        with np.load(folder / "surface.npz") as data:
            return cls(
                float(data["cap"]),
                data["mean"],
                data["scale"],
                {a: data[f"coef_{a.value}"] for a in Axis},
                {a: data[f"intercept_{a.value}"] for a in Axis},
            )


def train(rated: pd.DataFrame) -> SurfaceReader:
    """Fit on rated texts (`ratings.human_training`: `text`, z-scored `V` and `A`) with alpha 10 and the 60-word cap."""
    cap = float(np.log1p(CLIP_WORDS))
    x = statistics(rated["text"].to_numpy(object), cap)
    scaler = StandardScaler().fit(x)
    z = scaler.transform(x)
    ridges = {a: Ridge(alpha=ALPHA).fit(z, rated[a.value]) for a in Axis}
    return SurfaceReader(
        cap,
        scaler.mean_,
        scaler.scale_,
        {a: r.coef_ for a, r in ridges.items()},
        {a: np.asarray(r.intercept_, r.coef_.dtype) for a, r in ridges.items()},
    )
