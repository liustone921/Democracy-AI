"""The model's fitted numbers: z moments on fit, the chair constants, the two calibrations, the stack's term moments.

Moments and chair constants read one fixed fit subsample, 100,000 speeches drawn with seed 2026 (legacy night2.train,
r2_chairmean). The blend's calibration, the stack's term moments and the stack's calibration read the official test
inputs, no label (legacy final_pipeline.build, build_bag).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from affect import paths, readers, speeches
from affect.core import (
    CHAIR,
    SEED,
    Axis,
    Blend,
    Inputs,
    Language,
    Moments,
    Stack,
    Term,
    Weights,
    columns_of,
    languages,
    mixture,
)
from affect.speeches import Split

MODEL = "swap_bag"
WEIGHTS: Weights = {  # candidates.json bag_base, in its order (a sum's order fixes its rounding)
    Axis.VALENCE: {
        Language.FRENCH: {"T2n_V": 0.31457, "T3_V": 0.24965, "F3_V": 0.01946, "NFpbag_V": 0.3, "AV_V": 0.11632},
        Language.ENGLISH: {"T2_V": 0.3997, "T3_V": 0.2002, "M_V": 0.1001, "NN_V": 0.3},
    },
    Axis.AROUSAL: {
        Language.FRENCH: {"T2s_A": 0.5336, "S_A": 0.2664, "NF_A": 0.2},
        Language.ENGLISH: {"T2c_A": 0.1336, "S_A": 0.4, "M_A": 0.2664, "NN_A": 0.2},
    },
}
STACKED = {  # build_bag: w = Sigma^-1 rho, rho the leaderboard valences 0.63 and 0.49 of the two terms, r 0.619 on test
    Axis.VALENCE: {Axis.VALENCE.target: 0.530, "NFpbag_V": 0.162},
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


def fit_moments(artifacts: Path) -> Moments:
    """Writes moments.json: every reader under `artifacts` scored on the fit subsample, moments per language."""
    sample = subsample(speeches.load_split(Split.FIT))
    found = moments(readers.score(artifacts, sample), languages(sample.source))
    found.save(paths.moments_file(artifacts))
    return found


def chair_constants(weights: Weights, batch: Inputs) -> dict[Axis, dict[Language, float]]:
    """The weights' mixture's mean z on the batch's chair turns, per axis and language (legacy r2_chairmean)."""
    return {
        a: {lang: float(np.mean(m[batch.chair & (batch.language == lang)])) for lang in Language}
        for a, m in mixture(weights, batch).items()
    }


def calibration(z: dict[Axis, np.ndarray]) -> dict[Axis, tuple[float, float]]:
    """Each axis's mean and sd (ddof 0) over the scored inputs (legacy final_pipeline.build, build_bag's std)."""
    return {a: (float(np.mean(v)), float(np.std(v))) for a, v in z.items()}


def terms(blend: Blend, weights: dict[Axis, dict[str, float]], batch: Inputs) -> dict[Axis, dict[str, Term]]:
    """Each stacked term's weight with its column's mean and sd (ddof 0) over the scored inputs (build_bag's std)."""
    sources = Stack(blend, {}, {}).sources(batch)
    return {
        a: {c: Term(w, float(np.mean(sources[c])), float(np.std(sources[c]))) for c, w in per.items()}
        for a, per in weights.items()
    }


def fit_blend(artifacts: Path) -> Stack:
    """Writes blends/<MODEL>.json: chair constants on the fit draw's chair turns, then each calibration on the test."""
    found = Moments.load(paths.moments_file(artifacts))
    sample = subsample(speeches.load_split(Split.FIT))
    chairs = sample[sample.procedural_category.to_numpy() == CHAIR].reset_index(drop=True)
    chair = chair_constants(WEIGHTS, Inputs.of(readers.score(artifacts, chairs, columns_of(WEIGHTS)), chairs, found))
    targets = {a.target for a in Axis}
    columns = sorted(set(columns_of(WEIGHTS)) | {c for per in STACKED.values() for c in per if c not in targets})
    scored = speeches.from_csv(paths.DATA / SCORED)
    batch = Inputs.of(readers.score(artifacts, scored, columns), scored, found)
    blend = Blend(WEIGHTS, chair, calibration(Blend(WEIGHTS, chair, {}).z(batch)))  # a blend's z reads no calibration
    stacked = terms(blend, STACKED, batch)
    model = Stack(blend, stacked, calibration(Stack(blend, stacked, {}).z(batch)))  # nor does a stack's z
    path = paths.blend_file(artifacts, MODEL)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(path)
    return model
