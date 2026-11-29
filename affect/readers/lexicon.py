"""F3_V, F3_A: mean of French word norms over a French speech's own words, a word in a negation scope reflected.

The lexicon merges NRC VAD's French v1 translations with native French norms (EMONORM, FAN, EMA, FEEL): each source
z-scored, averaged per word, mapped by 0.5 + 0.15 z. A word is found exactly or after light inflection stripping. The
scope is the 3 words after a negator, stopped at clause punctuation; valence there reads 0.5 - 0.8 (v - 0.5), arousal
is kept (negation leaves intensity mostly unchanged). English rows are NaN. Port of r2comp.lex_scope, frnorms.lookup.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import numpy as np
import pandas as pd

from affect import ratings
from affect.core import Axis, Language, read_json, write_json
from affect.readers import one_language_scores, write_manifest
from affect.text import WORD

NEGATORS = {"pas", "plus", "jamais", "rien", "aucun", "aucune", "guère", "point", "ni", "sans", "nullement", "personne"}
CLAUSE = re.compile(r"[,;:.!?…()«»\"]")
ENDINGS = ("es", "s", "x", "e", "ée", "ées", "és", "é", "ent", "ons", "ez", "ait", "aient", "era", "ront", "rait")
SCOPE = 3
SHIFT = 0.8


def lookup(word: str, table: dict[str, float]) -> float | None:
    """A word's norm: the exact form, else a stem (an inflection stripped) or its e, er or é form; None if absent."""
    if word in table:
        return table[word]
    for ending in ENDINGS:
        if word.endswith(ending) and len(word) - len(ending) >= 3:
            stem = word[: -len(ending)]
            for candidate in (stem, stem + "e", stem + "er", stem + "é"):
                if candidate in table:
                    return table[candidate]
    return None


@dataclass(frozen=True, eq=False)
class LexiconReader:
    """The merged French norms per axis; scores French speeches only."""

    columns = ("F3_V", "F3_A")
    tables: dict[Axis, dict[str, float]]

    def means(self, text: str) -> dict[Axis, float]:
        """Mean norm per axis over the found words of one text, NaN for an axis with no found word."""
        found: dict[Axis, list[float]] = {a: [] for a in Axis}
        for clause in CLAUSE.split(text.lower()):
            left = 0
            for word in WORD.findall(clause.replace("’", "'")):
                word = word.split("'")[-1] if "'" in word else word
                if word in NEGATORS:
                    left = SCOPE
                    continue
                valence = lookup(word, self.tables[Axis.VALENCE])
                if valence is not None:
                    found[Axis.VALENCE].append(0.5 - SHIFT * (valence - 0.5) if left > 0 else valence)
                arousal = lookup(word, self.tables[Axis.AROUSAL])
                if arousal is not None:
                    found[Axis.AROUSAL].append(arousal)
                left = max(left - 1, 0)
        return {a: float(np.mean(found[a])) if found[a] else np.nan for a in Axis}

    def score(self, speeches: pd.DataFrame) -> pd.DataFrame:
        """F3_V and F3_A of each French speech's `text_spoken`; NaN on English rows."""

        def norms(french: pd.DataFrame) -> np.ndarray:
            return np.array([list(self.means(text).values()) for text in french["text_spoken"]], float)

        return one_language_scores(speeches, Language.FRENCH, self.columns, norms)

    def save(self, folder: Path) -> None:
        """lexicon.json ({"V": {word: norm}, "A": {...}}) and reader.json."""
        folder.mkdir(parents=True, exist_ok=True)
        write_json(folder / "lexicon.json", {a: {w: float(v) for w, v in self.tables[a].items()} for a in Axis})
        write_manifest(folder, self)

    @classmethod
    def load(cls, folder: Path) -> Self:
        """The reader saved in `folder`."""
        tables = read_json(folder / "lexicon.json")
        return cls({a: tables[a.value] for a in Axis})


def train(nrc: pd.DataFrame, norms: pd.DataFrame) -> LexiconReader:
    """Merge French NRC VAD (`ratings.nrc_vad`, French) with the native norms (`ratings.french_norms`), per axis."""
    tables = {}
    for a in Axis:
        z = [ratings.z_scores(s) for s in (nrc[a.value], norms[a.value])]
        tables[a] = {w: float(v) for w, v in (0.5 + 0.15 * pd.concat(z, axis=1).mean(axis=1)).dropna().items()}
    return LexiconReader(tables)
