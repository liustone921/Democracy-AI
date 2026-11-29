"""The blend's fitted numbers: z moments on fit speeches, the chair constants, the calibration on the scored inputs.

Moments and chair constants read one fixed fit subsample, 100,000 speeches drawn with seed 2026 (legacy night2.train,
r2_chairmean); the calibration reads the official test inputs, no label (legacy final_pipeline.reference). The French
encoder's pseudo labels come from here too: the weights' French mixture without the encoder columns.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from affect import paths, readers, speeches
from affect.core import SEED, Axis, Blend, Inputs, Language, Moments, Weights, columns_of, languages, mixture
from affect.speeches import Split

MODEL = "p0na_rechair"
WEIGHTS: dict[str, Weights] = {  # candidates.json, legacy weights, in their order (a sum's order fixes its rounding)
    MODEL: {
        Axis.VALENCE: {
            Language.FRENCH: {"T2n_V": 0.35598, "T3_V": 0.28251, "F3_V": 0.02202, "NF_V": 0.33949},
            Language.ENGLISH: {"T2_V": 0.3997, "T3_V": 0.2002, "M_V": 0.1001, "NN_V": 0.3},
        },
        Axis.AROUSAL: {
            Language.FRENCH: {"T2s_A": 0.5336, "S_A": 0.2664, "NF_A": 0.2},
            Language.ENGLISH: {"T2c_A": 0.1336, "S_A": 0.4, "M_A": 0.2664, "NN_A": 0.2},
        },
    },
}
SUBSAMPLE = 100_000
SCALES = {"T2n_V": "T2_V", "T2s_A": "T2_A"}  # a bridge reproduces the English ridge score and keeps its scale
SCORED = "x_test_final.csv"  # the scored inputs: the official test file, read without any label


def subsample(fit: pd.DataFrame) -> pd.DataFrame:
    """The fixed fit subsample: 100,000 speeches drawn without replacement, seed 2026, in draw order."""
    rows = np.random.default_rng(SEED).choice(len(fit), SUBSAMPLE, replace=False)
    return fit.iloc[rows].reset_index(drop=True)


def moments(raw: pd.DataFrame, language: np.ndarray) -> Moments:
    """Mean and sd (ddof 0, NaN skipped) of each raw column per language; (0, 1) in a language it never reads.

    A bridge column takes the English pair of the ridge column it reproduces, in both languages (legacy night2.train).
    """
    values = {c: {lang: _pair(raw[c].to_numpy(float)[language == lang]) for lang in Language} for c in raw.columns}
    for bridge, ridge in SCALES.items():
        if bridge in values:
            values[bridge] = dict.fromkeys(Language, values[ridge][Language.ENGLISH])
    return Moments(values)


def _pair(values: np.ndarray) -> tuple[float, float]:
    """One language's (mean, sd), or (0, 1) when no value is finite."""
    if not np.isfinite(values).any():
        return 0.0, 1.0
    return float(np.nanmean(values)), float(np.nanstd(values))


def chair_constants(weights: Weights, batch: Inputs) -> dict[Axis, dict[Language, float]]:
    """The weights' mixture's mean z on the batch's chair turns, per axis and language (legacy r2_chairmean)."""
    return {a: {lang: float(np.mean(m[batch.chair & (batch.language == lang)])) for lang in Language}
            for a, m in mixture(weights, batch).items()}


def calibration(blend: Blend, batch: Inputs) -> dict[Axis, tuple[float, float]]:
    """The blended z's mean and sd (ddof 0) per axis over the batch (legacy final_pipeline.reference)."""
    return {a: (float(np.mean(z)), float(np.std(z))) for a, z in blend.z(batch).items()}


def renormalised(weights: Weights, dropped: set[str]) -> Weights:
    """The weights without the `dropped` columns, each axis and language's remaining weights rescaled to sum to 1."""
    kept = {a: {lang: {c: v for c, v in w.items() if c not in dropped} for lang, w in per.items()}
            for a, per in weights.items()}
    return {a: {lang: {c: v / sum(w.values()) for c, v in w.items()} for lang, w in per.items()}
            for a, per in kept.items()}


def fit_moments(artifacts: Path) -> Moments:
    """Writes moments.json: every reader under `artifacts` scored on the fit subsample, moments per language."""
    sample = subsample(speeches.load_split(Split.FIT))
    found = moments(readers.score(artifacts, sample), languages(sample.source))
    found.save(paths.moments_file(artifacts))
    return found


def fit_blend(artifacts: Path, model: str = MODEL) -> Blend:
    """Writes blends/<model>.json: the weights, the chair constants on the fit subsample, the calibration."""
    weights = WEIGHTS[model]
    columns, found = columns_of(weights), Moments.load(paths.moments_file(artifacts))
    sample = subsample(speeches.load_split(Split.FIT))
    chair = chair_constants(weights, Inputs.of(readers.score(artifacts, sample, columns), sample, found))
    scored = speeches.from_csv(paths.DATA / SCORED)
    uncalibrated = Blend(weights, chair, {})  # its z reads no calibration
    batch = Inputs.of(readers.score(artifacts, scored, columns), scored, found)
    blend = Blend(weights, chair, calibration(uncalibrated, batch))
    path = paths.blend_file(artifacts, model)
    path.parent.mkdir(parents=True, exist_ok=True)
    blend.save(path)
    return blend


def pseudo_labels(artifacts: Path, weights: Weights) -> pd.DataFrame:
    """The French encoder's pseudo targets (id, target_V, target_A): every French fit speech's z mixture.

    `weights` holds no encoder column (renormalised); their z use moments measured on the fit subsample, as fit_moments.
    """
    french = {a: {Language.FRENCH: per[Language.FRENCH]} for a, per in weights.items()}
    columns, fit = columns_of(french), speeches.load_split(Split.FIT)
    measured = sorted(set(columns) | {SCALES[c] for c in columns if c in SCALES})  # a bridge's scale is its ridge's
    sample = subsample(fit)
    found = moments(readers.score(artifacts, sample, measured), languages(sample.source))
    rows = fit[languages(fit.source) == Language.FRENCH].reset_index(drop=True)
    mixed = mixture(french, Inputs.of(readers.score(artifacts, rows, columns), rows, found))
    return pd.DataFrame({"id": rows.id.to_numpy(), **{f"target_{a.value}": mixed[a] for a in Axis}})
