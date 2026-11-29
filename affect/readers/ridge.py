"""T2 and T2c, the human-ratings ridge: TF-IDF words and characters, NRC statistics and word2vec, a ridge per axis.

T2 learns EmoBank and Facebook-VA (alpha 3) and blends its valence with a LightGBM on the dense blocks (legacy
human.Ensemble); T2c adds Cochrane's training 80 % at weight 3 (alpha 10, legacy t2coch.T2c). Both read the whole text
of English speeches; French rows stay NaN here and are read by the bridges (bridge.py). Port of human.py, r2_t2e.py.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Self

import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from affect import ratings
from affect.core import SEED, Axis, Language, read_json, write_json
from affect.readers import Manifest, one_language_scores, write_manifest
from affect.readers.word2vec import Embedding, Vectors

TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)?")  # the words the NRC statistics look up
VECTORS = "sif"  # the artifacts subfolder holding the English word2vec vectors (word2vec.SifReader writes them)
CHUNK = 1_000  # speeches per feature matrix, so that long speeches' character n-grams stay small in memory
BOOSTER = {
    "objective": "regression",
    "num_leaves": 31,
    "learning_rate": 0.03,
    "min_child_samples": 20,
    "feature_fraction": 0.7,
    "verbose": -1,
    "seed": SEED,
}
BOOSTER_ROUNDS = 600
FOLDS = 5
RIDGE_SHARE, BOOSTER_SHARE = 0.75, 0.25

Lexicon = dict[Axis, dict[str, float]]  # NRC VAD's English words, valence and arousal on [0, 1]


@dataclass(frozen=True)
class Tfidf:
    """A TF-IDF's settings that differ from scikit-learn's defaults (lowercase, l2 norm, smoothed idf)."""

    analyzer: str
    ngram_range: tuple[int, int]
    min_df: int
    max_features: int = 200_000
    sublinear_tf: bool = True

    def vectorizer(self, vocabulary: dict[str, int] | None = None) -> TfidfVectorizer:
        """An unfitted vectoriser; given a vocabulary, one that transforms once its idf is set."""
        return TfidfVectorizer(
            analyzer=self.analyzer,
            ngram_range=self.ngram_range,
            min_df=self.min_df,
            max_features=self.max_features,
            sublinear_tf=self.sublinear_tf,
            vocabulary=vocabulary,
        )

    @classmethod
    def of(cls, vectorizer: TfidfVectorizer) -> Self:
        """The settings of a vectoriser, so that a saved one rebuilds the same analyzer."""
        p = vectorizer.get_params()
        return cls(p["analyzer"], tuple(p["ngram_range"]), p["min_df"], p["max_features"], p["sublinear_tf"])


WORD = Tfidf("word", (1, 2), min_df=2)
CHAR = Tfidf("char_wb", (2, 5), min_df=3)


@dataclass(frozen=True)
class Recipe:
    """How one ridge trains: its column prefix, alpha, Cochrane's weight (None: no Cochrane rows), T2's booster."""

    prefix: str
    alpha: float
    cochrane_weight: float | None
    booster: bool
    nrc_weight: float = 0.3
    w2v_weight: float = 1.0

    @property
    def columns(self) -> tuple[str, ...]:
        """The raw score columns, valence then arousal."""
        return tuple(f"{self.prefix}_{axis.value}" for axis in Axis)


T2 = Recipe("T2", alpha=3.0, cochrane_weight=None, booster=True)
T2C = Recipe("T2c", alpha=10.0, cochrane_weight=3.0, booster=False)  # weight 3: the speaker-grouped CV's pick


def nrc_statistics(texts: list[str], lexicon: Lexicon) -> np.ndarray:
    """Per text, for V then A: mean, min, max, share above 0.6 and below 0.4 of matched words; coverage, log hits."""
    rows = []
    for text in texts:
        tokens = TOKEN.findall(text.lower())
        row: list[float] = []
        for axis in Axis:
            words = lexicon[axis]
            s = np.array([words[w] for w in tokens if w in words])
            row += [s.mean(), s.min(), s.max(), (s > 0.6).mean(), (s < 0.4).mean()] if len(s) else [0.5, 0.5, 0.5, 0, 0]
        hits = sum(w in lexicon[Axis.VALENCE] for w in tokens)
        rows.append(row + [hits / max(len(tokens), 1), np.log1p(hits)])
    return np.array(rows, np.float32)


def _load_vectorizer(folder: Path, name: str, settings: dict) -> TfidfVectorizer:
    """The saved vectoriser `name`: its settings, its fixed vocabulary (JSON) and its idf (.npy)."""
    tfidf = Tfidf(**(settings | {"ngram_range": tuple(settings["ngram_range"])}))
    vectorizer = tfidf.vectorizer(read_json(folder / f"{name}_vocabulary.json"))
    vectorizer.idf_ = np.load(folder / f"{name}_idf.npy")
    return vectorizer


@dataclass(frozen=True, eq=False)
class Features:
    """What a ridge reads: word and character TF-IDF, standardised NRC statistics, word2vec, each block weighted."""

    word: TfidfVectorizer
    char: TfidfVectorizer
    lexicon: Lexicon
    nrc_mean: np.ndarray
    nrc_scale: np.ndarray
    nrc_weight: float
    w2v_weight: float
    embedding: Embedding

    @classmethod
    def fit(cls, texts: list[str], lexicon: Lexicon, embedding: Embedding, recipe: Recipe) -> Self:
        """Vectorisers and NRC scaler fitted on every rated text."""
        scaler = StandardScaler().fit(nrc_statistics(texts, lexicon))
        return cls(
            WORD.vectorizer().fit(texts),
            CHAR.vectorizer().fit(texts),
            lexicon,
            scaler.mean_,
            scaler.scale_,
            recipe.nrc_weight,
            recipe.w2v_weight,
            embedding,
        )

    def matrices(self, texts: list[str]) -> tuple[sp.csr_matrix, np.ndarray]:
        """The ridge's sparse rows and the booster's dense ones; NRC standardised in float32, as StandardScaler does."""
        nrc = nrc_statistics(texts, self.lexicon)
        vectors = self.embedding.embed(texts)
        scaled = (nrc - self.nrc_mean.astype(np.float32)) / self.nrc_scale.astype(np.float32)
        blocks = [
            self.word.transform(texts),
            self.char.transform(texts),
            sp.csr_matrix(scaled * self.nrc_weight),
            sp.csr_matrix(vectors * self.w2v_weight),
        ]
        return sp.hstack(blocks).tocsr(), np.hstack([vectors, nrc])

    def save(self, folder: Path) -> None:
        """Each vectoriser's vocabulary and idf, settings.json, nrc_lexicon.json and nrc_scaler.npz."""
        settings: dict[str, object] = {"nrc_weight": self.nrc_weight, "w2v_weight": self.w2v_weight}
        for name, vectorizer in (("word", self.word), ("char", self.char)):
            settings[name] = asdict(Tfidf.of(vectorizer))
            write_json(folder / f"{name}_vocabulary.json", {t: int(i) for t, i in vectorizer.vocabulary_.items()})
            np.save(folder / f"{name}_idf.npy", vectorizer.idf_)
        write_json(folder / "settings.json", settings)
        write_json(folder / "nrc_lexicon.json", self.lexicon)
        np.savez(folder / "nrc_scaler.npz", mean=self.nrc_mean, scale=self.nrc_scale)

    @classmethod
    def load(cls, folder: Path) -> Self:
        """The features saved in `folder`, with the English word2vec of the artifacts folder's VECTORS."""
        settings, lexicon = read_json(folder / "settings.json"), read_json(folder / "nrc_lexicon.json")
        with np.load(folder / "nrc_scaler.npz") as scaler:
            mean, scale = scaler["mean"], scaler["scale"]
        word, char = (_load_vectorizer(folder, name, settings[name]) for name in ("word", "char"))
        embedding = Vectors.load(folder.parent / VECTORS, Language.ENGLISH).embedding()
        return cls(
            word,
            char,
            {axis: lexicon[axis.value] for axis in Axis},
            mean,
            scale,
            settings["nrc_weight"],
            settings["w2v_weight"],
            embedding,
        )


@dataclass(frozen=True, eq=False)
class ValenceBooster:
    """T2's valence partner: LightGBM on word2vec and raw NRC statistics, with out-of-fold moments of both scores."""

    model: lgb.Booster
    moments: tuple[float, ...]  # ridge mean, ridge sd, booster mean, booster sd

    def blend(self, ridge: np.ndarray, dense: np.ndarray) -> np.ndarray:
        """0.75 z(ridge) + 0.25 z(booster), each z with its out-of-fold moments."""
        ridge_mean, ridge_sd, booster_mean, booster_sd = self.moments
        boosted = np.asarray(self.model.predict(dense))
        return RIDGE_SHARE * (ridge - ridge_mean) / ridge_sd + BOOSTER_SHARE * (boosted - booster_mean) / booster_sd

    def save(self, folder: Path) -> None:
        """booster.txt (LightGBM's model text) and booster.json (the moments)."""
        self.model.save_model(folder / "booster.txt")
        write_json(folder / "booster.json", {"moments": list(self.moments)})

    @classmethod
    def load(cls, folder: Path) -> Self:
        """The booster saved in `folder`."""
        moments = read_json(folder / "booster.json")["moments"]
        return cls(lgb.Booster(model_file=folder / "booster.txt"), tuple(float(m) for m in moments))


@dataclass(frozen=True, eq=False)
class HumanRidge:
    """A fitted T2 or T2c: its features, a ridge (coefficients, intercept) per axis, T2's valence booster."""

    columns: tuple[str, ...]
    features: Features
    ridges: dict[Axis, tuple[np.ndarray, float]]
    booster: ValenceBooster | None

    def predict(self, texts: list[str]) -> dict[Axis, np.ndarray]:
        """Each axis's raw score of a batch of texts."""
        x, dense = self.features.matrices(texts)
        scores = {axis: x @ coef + intercept for axis, (coef, intercept) in self.ridges.items()}
        if self.booster is not None:
            scores[Axis.VALENCE] = self.booster.blend(scores[Axis.VALENCE], dense)
        return scores

    def score(self, speeches: pd.DataFrame) -> pd.DataFrame:
        """English speeches' scores on their whole `text_spoken`, CHUNK at a time; French rows stay NaN."""

        def predictions(english: pd.DataFrame) -> np.ndarray:
            texts = english["text_spoken"].tolist()
            parts = [self.predict(texts[i : i + CHUNK]) for i in range(0, len(texts), CHUNK)]
            return np.column_stack([np.concatenate([p[axis] for p in parts]) for axis in Axis])

        return one_language_scores(speeches, Language.ENGLISH, self.columns, predictions)

    def save(self, folder: Path) -> None:
        """The features, ridge.npz (coef_V, intercept_V, coef_A, intercept_A), T2's booster, then reader.json."""
        folder.mkdir(parents=True, exist_ok=True)
        self.features.save(folder)
        np.savez(
            folder / "ridge.npz",
            **{f"coef_{a.value}": c for a, (c, _) in self.ridges.items()},
            **{f"intercept_{a.value}": np.float64(i) for a, (_, i) in self.ridges.items()},
        )
        if self.booster is not None:
            self.booster.save(folder)
        write_manifest(folder, self)

    @classmethod
    def load(cls, folder: Path) -> Self:
        """The reader saved in `folder`; a folder without booster.txt is a ridge alone (T2c)."""
        columns = Manifest.read(folder).columns
        with np.load(folder / "ridge.npz") as arrays:
            ridges = {a: (arrays[f"coef_{a.value}"], float(arrays[f"intercept_{a.value}"])) for a in Axis}
        booster = ValenceBooster.load(folder) if (folder / "booster.txt").exists() else None
        return cls(columns, Features.load(folder), ridges, booster)


def english_lexicon(public: Path) -> Lexicon:
    """NRC VAD v2.1's English words (ratings.nrc_vad), the NRC statistics' lexicon."""
    norms = ratings.nrc_vad(public, Language.ENGLISH)
    return {axis: norms[axis.value].to_dict() for axis in Axis}


def rated(public: Path, recipe: Recipe) -> pd.DataFrame:
    """A recipe's rated rows (text, z-scored V and A, weight): EmoBank, Facebook-VA, then Cochrane's training 80 %."""
    human = ratings.human_training(public)[["text", "V", "A"]].assign(weight=1.0)
    if recipe.cochrane_weight is None:
        return human
    cochrane = ratings.cochrane(public, Language.ENGLISH)
    kept = cochrane[~cochrane.held.to_numpy(bool)][["text", "V", "A"]].assign(weight=recipe.cochrane_weight)
    return pd.concat([human, kept], ignore_index=True)


def train(rated: pd.DataFrame, lexicon: Lexicon, embedding: Embedding, recipe: Recipe) -> HumanRidge:
    """Fits T2 or T2c: the features on every rated text, each axis's ridge on its rated rows, then T2's booster."""
    texts = rated["text"].tolist()
    features = Features.fit(texts, lexicon, embedding, recipe)
    x, dense = features.matrices(texts)
    weight = rated["weight"].to_numpy(float)
    ridges: dict[Axis, tuple[np.ndarray, float]] = {}
    for axis in Axis:
        y = rated[axis.value].to_numpy(float)
        rows = ~np.isnan(y)
        fit = Ridge(alpha=recipe.alpha).fit(x[rows], y[rows], sample_weight=weight[rows])
        ridges[axis] = (fit.coef_, float(fit.intercept_))
    booster = train_booster(rated, lexicon, embedding, recipe, dense) if recipe.booster else None
    return HumanRidge(recipe.columns, features, ridges, booster)


def train_booster(
    rated: pd.DataFrame, lexicon: Lexicon, embedding: Embedding, recipe: Recipe, dense: np.ndarray
) -> ValenceBooster:
    """T2's valence booster on the rated rows' dense blocks; its and the ridge's 5-fold out-of-fold moments."""
    y = rated["V"].to_numpy(float)
    ridge_oof, booster_oof = np.zeros(len(rated)), np.zeros(len(rated))
    plain = replace(recipe, booster=False)
    for a, b in KFold(FOLDS, shuffle=True, random_state=SEED).split(dense):
        fold = train(rated.iloc[a], lexicon, embedding, plain)
        ridge_oof[b] = fold.predict(rated["text"].iloc[b].tolist())[Axis.VALENCE]
        booster_oof[b] = lgb.train(BOOSTER, lgb.Dataset(dense[a], y[a]), BOOSTER_ROUNDS).predict(dense[b])
    model = lgb.train(BOOSTER, lgb.Dataset(dense, y), BOOSTER_ROUNDS)
    moments = (ridge_oof.mean(), ridge_oof.std(), booster_oof.mean(), booster_oof.std())
    return ValenceBooster(model, tuple(float(m) for m in moments))
