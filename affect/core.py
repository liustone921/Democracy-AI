"""The package's shared vocabulary: axes, languages, chambers, the reader contract, z moments, the blend, the stack.

A reader turns speeches into raw scores. Moments turn raw scores into z per language. The blend weighs the z columns
per axis and language, pins chair turns to a constant, and calibrates to the labels' mean 0.5 and sd 0.1, which is
where Lin's concordance correlation equals the plain correlation. The stack, the model predict runs, weighs again on
some axes the blend's prediction and z columns, each standardised, and calibrates again. This module imports no other
module of the package.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol, Self

import numpy as np
import pandas as pd

SEED = 2026
CHAIR = "chair_procedural"
DECIMALS = 6  # a submitted file's precision: predict writes it, a stack reads its blend's prediction at it


class Axis(StrEnum):
    VALENCE = "V"
    AROUSAL = "A"

    @property
    def target(self) -> str:
        """The column name the organisers' template uses for this axis."""
        return {Axis.VALENCE: "valence_chunks_weighted_mean", Axis.AROUSAL: "arousal_chunks_weighted_mean"}[self]


class Language(StrEnum):
    FRENCH = "fr"
    ENGLISH = "en"


class Chamber(StrEnum):
    ASSEMBLEE = "assemblee"
    SENAT = "senat"
    COMMONS = "uk_commons"
    CONGRESS = "us_congress"

    @property
    def language(self) -> Language:
        return Language.FRENCH if self in (Chamber.ASSEMBLEE, Chamber.SENAT) else Language.ENGLISH


Weights = dict[Axis, dict[Language, dict[str, float]]]  # per axis and language, each z column's weight, in order


def languages(sources: pd.Series | np.ndarray) -> np.ndarray:
    """Each speech's language ("fr" or "en") from its chamber; an unknown chamber is an error, never a guess."""
    return np.array([Chamber(s).language.value for s in np.asarray(sources)], dtype=object)


def read_json(path: Path) -> Any:
    """A JSON file's value, read as UTF-8 so that every platform reads the same; each caller gives it its type."""
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: object) -> None:
    """Writes `value` as indented UTF-8 JSON; an enum, as a key or a value, is written as its value."""
    path.write_text(json.dumps(value, indent=1, ensure_ascii=False), encoding="utf-8")


class Reader(Protocol):
    """A fitted component that scores any batch of speeches, each row on its own, and lives as plain files.

    `columns` names the raw score columns it writes (for example "T2_V", "T2_A"); a row in a language the reader does
    not cover is NaN. `score` reads a clean frame (speeches.py), whose `text_spoken` is never missing. `save` ends
    with readers.write_manifest. Training is not part of the contract: each component module has its own `train`
    function, with the inputs that component really needs.
    """

    columns: tuple[str, ...]

    def score(self, speeches: pd.DataFrame) -> pd.DataFrame: ...

    def save(self, folder: Path) -> None: ...

    @classmethod
    def load(cls, folder: Path) -> Self: ...


@dataclass(frozen=True)
class Moments:
    """Mean and sd of each raw score column per language, measured on fit speeches; z = (raw - mean) / sd."""

    values: dict[str, dict[Language, tuple[float, float]]]

    def z(self, raw: pd.DataFrame, language: np.ndarray) -> pd.DataFrame:
        """Per-language z of every column of `raw`; NaN (a column absent in a language) becomes 0, the mean."""
        out = {}
        for column in raw.columns:
            stats = self.values[column]
            mean = np.where(language == Language.FRENCH, stats[Language.FRENCH][0], stats[Language.ENGLISH][0])
            sd = np.where(language == Language.FRENCH, stats[Language.FRENCH][1], stats[Language.ENGLISH][1])
            out[column] = np.nan_to_num((raw[column].to_numpy(float) - mean) / sd)
        return pd.DataFrame(out, index=raw.index)

    def save(self, path: Path) -> None:
        write_json(path, self.values)

    @classmethod
    def load(cls, path: Path) -> Moments:
        data = read_json(path)
        return cls({c: {Language(lang): (v[0], v[1]) for lang, v in per.items()} for c, per in data.items()})


@dataclass(frozen=True, eq=False)
class Inputs:
    """What a blend reads of a batch: the z of its columns, each speech's language, the chair-turn mask."""

    z: pd.DataFrame
    language: np.ndarray
    chair: np.ndarray

    @classmethod
    def of(cls, raw: pd.DataFrame, speeches: pd.DataFrame, moments: Moments) -> Inputs:
        """The inputs of a clean frame whose readers wrote `raw`: z with `moments`, its languages, its chair turns."""
        language = languages(speeches["source"])
        return cls(moments.z(raw, language), language, speeches["procedural_category"].to_numpy() == CHAIR)


def columns_of(weights: Weights) -> list[str]:
    """Every column a set of weights reads, sorted."""
    return sorted({c for per in weights.values() for w in per.values() for c in w})


def mixture(weights: Weights, inputs: Inputs) -> dict[Axis, np.ndarray]:
    """Weighted z per axis, each row with its language's weights summed in their order (the order fixes the rounding)."""
    out = {}
    for axis, per in weights.items():
        mixed = np.zeros(len(inputs.z))
        for language, w in per.items():
            rows = inputs.language == language
            mixed[rows] = sum(v * inputs.z[c].to_numpy()[rows] for c, v in w.items())
        out[axis] = mixed
    return out


@dataclass(frozen=True)
class Blend:
    """The fusion of one model: weights over z columns per axis and language, the chair constant, the calibration.

    `chair[axis][language]` is the blended z every chair turn receives, measured as the mixture's mean on fit chair
    turns. `calibration[axis]` is the blended z's mean and sd over the scored inputs, frozen once so that a batch of
    any size gets the same prediction for the same speech.
    """

    weights: Weights
    chair: dict[Axis, dict[Language, float]]
    calibration: dict[Axis, tuple[float, float]]

    def columns(self) -> list[str]:
        """Every column the blend reads, sorted."""
        return columns_of(self.weights)

    def z(self, inputs: Inputs) -> dict[Axis, np.ndarray]:
        """The blended z per axis: the weights' mixture, every chair turn set to its language's constant."""
        out = {}
        for axis, mixed in mixture(self.weights, inputs).items():
            constant = self.chair[axis]
            pinned = np.where(inputs.language == Language.FRENCH, constant[Language.FRENCH], constant[Language.ENGLISH])
            out[axis] = np.where(inputs.chair, pinned, mixed)
        return out

    def predict(self, inputs: Inputs) -> dict[Axis, np.ndarray]:
        """Calibrated predictions in [0, 1] of the blended z (`calibrated`)."""
        return {axis: calibrated(blended, self.calibration[axis]) for axis, blended in self.z(inputs).items()}

    @classmethod
    def of(cls, data: dict[str, Any]) -> Blend:
        """The blend a JSON value holds, as `asdict` wrote it."""
        return cls(
            weights={Axis(a): {Language(lang): w for lang, w in per.items()} for a, per in data["weights"].items()},
            chair={Axis(a): {Language(lang): v for lang, v in per.items()} for a, per in data["chair"].items()},
            calibration={Axis(a): (v[0], v[1]) for a, v in data["calibration"].items()},
        )


def calibrated(z: np.ndarray, calibration: tuple[float, float]) -> np.ndarray:
    """0.5 + 0.1 times z standardised with its frozen (mean, sd) over the scored inputs, clipped to [0, 1]."""
    mean, sd = calibration
    return np.clip(0.5 + 0.1 * (z - mean) / sd, 0, 1)


@dataclass(frozen=True)
class Term:
    """One input of a stack's axis: its weight, and its frozen mean and sd (ddof 0) over the scored inputs."""

    weight: float
    mean: float
    sd: float


@dataclass(frozen=True)
class Stack:
    """The model predict runs: a blend, then on each stacked axis a weighted sum of standardised terms, recalibrated.

    A term names a column: an axis's official target is the blend's prediction on that axis, read at DECIMALS as the
    legacy stack read the submitted file; any other name is a z column of the inputs (0 on the rows of a language its
    reader does not cover). An axis without terms keeps the blend's prediction, so a stack without terms is its blend.
    The blend clips its predictions to [0, 1] before the stack reads them, so the two stages fold into no single blend.
    """

    blend: Blend
    terms: dict[Axis, dict[str, Term]]
    calibration: dict[Axis, tuple[float, float]]

    def columns(self) -> list[str]:
        """Every z column the blend and the terms read, sorted."""
        targets = {a.target for a in Axis}
        named = {c for per in self.terms.values() for c in per if c not in targets}
        return sorted(set(self.blend.columns()) | named)

    def sources(self, inputs: Inputs) -> dict[str, np.ndarray]:
        """Every column a term may name on a batch: the inputs' z columns and the blend's predictions at DECIMALS."""
        predicted = self.blend.predict(inputs)
        columns = {c: inputs.z[c].to_numpy() for c in inputs.z.columns}
        return columns | {a.target: np.round(predicted[a], DECIMALS) for a in Axis}

    def z(self, inputs: Inputs) -> dict[Axis, np.ndarray]:
        """Each stacked axis's terms, standardised with their frozen moments, weighed and summed in their order."""
        values = self.sources(inputs)
        return {
            axis: sum(t.weight * ((values[c] - t.mean) / t.sd) for c, t in per.items())
            for axis, per in self.terms.items()
        }

    def predict(self, inputs: Inputs) -> dict[Axis, np.ndarray]:
        """Predictions in [0, 1]: a stacked axis's z calibrated with the stack's calibration, else the blend's."""
        stacked = {axis: calibrated(z, self.calibration[axis]) for axis, z in self.z(inputs).items()}
        return self.blend.predict(inputs) | stacked

    def save(self, path: Path) -> None:
        """Writes the stack, its blend inside, as one plain JSON file (blends/<model>.json)."""
        write_json(path, asdict(self))

    @classmethod
    def load(cls, path: Path) -> Stack:
        """The stack `save` wrote at `path`."""
        data = read_json(path)
        return cls(
            blend=Blend.of(data["blend"]),
            terms={Axis(a): {c: Term(**t) for c, t in per.items()} for a, per in data["terms"].items()},
            calibration={Axis(a): (v[0], v[1]) for a, v in data["calibration"].items()},
        )
