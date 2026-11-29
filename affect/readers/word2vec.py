"""M_V, M_A (SifReader) and T3_V, T3_A (AxesReader): readers of our own debate word2vec, one model per language.

The skip-gram vectors are trained on fit's speeches, the first of each validation group. A text reads the SIF-weighted
mean of its in-vocabulary words, weight 1e-3 / (1e-3 + frequency), over unit vectors.
M: a ridge from the English SIF embedding to EmoBank and Facebook-VA ratings; a French speech is embedded through an
orthogonal Procrustes map of the French vectors onto the English ones (port of r2_procrustes).
T3: per language, the axis between the centroids of fixed positive and negative seed words; a word scores its
projection centred on the vocabulary, a speech the SIF-weighted mean of its words' scores (port of t3).
"""

from __future__ import annotations

from collections.abc import Collection, Iterable
from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Self

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from affect.core import SEED, Axis, Language, languages, read_json, write_json
from affect.readers import write_manifest
from affect.text import WORD

if TYPE_CHECKING:
    from gensim.models import KeyedVectors

SIF_ALPHA = 1.0
SHARED_MIN_COUNT = 50  # an identical token anchors the map when seen this often in both languages
SEED_WORDS = {  # per language and axis: (positive seeds, negative seeds), fixed once and never tuned
    Language.ENGLISH: {
        Axis.VALENCE: (
            "good nice excellent positive fortunate correct superior welcome proud success hope congratulate",
            "bad nasty poor negative unfortunate wrong inferior shame disgrace failure crisis threat",
        ),
        Axis.AROUSAL: (
            "outrageous furious angry alarming shocking urgent appalling disgraceful scandal outrage excited thrilled",
            "calm quiet routine technical steady gentle peaceful relaxed modest ordinary procedural minor",
        ),
    },
    Language.FRENCH: {
        Axis.VALENCE: (
            "bon excellent positif heureux juste réussite merci félicite fier progrès espoir bravo",
            "mauvais négatif malheureux faux échec honte scandale crise inacceptable grave menace catastrophe",
        ),
        Axis.AROUSAL: (
            (
                "scandaleux furieux colère inadmissible honteux indignation révoltant choquant urgence insupportable "
                "intolérable scandale"
            ),
            (
                "calme tranquille serein technique simple ordinaire modeste paisible apaisé rédactionnel précision "
                "coordination"
            ),
        ),
    },
}


@dataclass(frozen=True)
class Skipgram:
    """The gensim Word2Vec settings of the legacy training call (t3.train)."""

    vector_size: int = 200
    window: int = 5
    min_count: int = 5
    sg: int = 1
    negative: int = 10
    epochs: int = 5
    workers: int = 8
    seed: int = SEED


def tokens(texts: Iterable[str]) -> list[list[str]]:
    """Each text's lowercased words, the tokenisation of the training corpus and of every reader of the vectors."""
    return [WORD.findall(t.lower()) for t in texts]


@dataclass(frozen=True, eq=False)
class Vocabulary:
    """One model's words in index order with their corpus counts, which give each word its SIF weight."""

    words: tuple[str, ...]
    counts: np.ndarray

    @cached_property
    def index(self) -> dict[str, int]:
        """Each word's row in the model's vectors."""
        return {w: i for i, w in enumerate(self.words)}

    @cached_property
    def sif(self) -> np.ndarray:
        """Each word's weight 1e-3 / (1e-3 + its share of the corpus), float64."""
        counts = self.counts.astype(float)
        return 1e-3 / (1e-3 + counts / counts.sum())

    def positions(self, words: Iterable[str]) -> list[int]:
        """The index of each in-vocabulary word, repeats kept, other words dropped."""
        index = self.index
        return [index[w] for w in words if w in index]

    def save(self, path: Path) -> None:
        """A JSON file {"words": [...], "counts": [...]}, in index order."""
        write_json(path, {"words": list(self.words), "counts": self.counts.tolist()})

    @classmethod
    def load(cls, path: Path) -> Self:
        """The vocabulary saved at `path`."""
        data = read_json(path)
        return cls(tuple(data["words"]), np.array(data["counts"], np.int64))


@dataclass(frozen=True, eq=False)
class Embedding:
    """SIF-weighted mean of word vectors, `matrix` holding one row per vocabulary word."""

    vocabulary: Vocabulary
    matrix: np.ndarray

    def embed(self, texts: Collection[str]) -> np.ndarray:
        """Float32 embedding of each text, zeros for a text with no in-vocabulary word."""
        sif = self.vocabulary.sif
        out = np.zeros((len(texts), self.matrix.shape[1]), np.float32)
        for i, words in enumerate(tokens(texts)):
            k = self.vocabulary.positions(words)
            if k:
                out[i] = (self.matrix[k] * sif[k, None]).sum(0) / sif[k].sum()
        return out


@dataclass(frozen=True, eq=False)
class Vectors:
    """One language's trained word2vec: its vocabulary and gensim's raw float32 vectors, one row per word."""

    vocabulary: Vocabulary
    matrix: np.ndarray

    @classmethod
    def of(cls, keyed: KeyedVectors) -> Self:
        """The vocabulary, counts and vectors of a gensim model's `wv`."""
        words = tuple(keyed.index_to_key)
        return cls(Vocabulary(words, np.array([keyed.get_vecattr(w, "count") for w in words], np.int64)), keyed.vectors)

    def unit_vectors(self) -> np.ndarray:
        """Each word's vector divided by its norm, float32."""
        return self.matrix / np.linalg.norm(self.matrix, axis=1, keepdims=True)

    def embedding(self, rotation: np.ndarray | None = None) -> Embedding:
        """The SIF embedding over the unit vectors, mapped by `rotation` when given (French onto English)."""
        unit = self.unit_vectors()
        return Embedding(self.vocabulary, unit if rotation is None else unit @ rotation)

    def save(self, folder: Path, language: Language) -> None:
        """vectors_{lang}.npy and vocabulary_{lang}.json in `folder`."""
        np.save(folder / f"vectors_{language.value}.npy", self.matrix)
        self.vocabulary.save(folder / f"vocabulary_{language.value}.json")

    @classmethod
    def load(cls, folder: Path, language: Language) -> Self:
        """One language's vectors saved in `folder`."""
        vocabulary = Vocabulary.load(folder / f"vocabulary_{language.value}.json")
        return cls(vocabulary, np.load(folder / f"vectors_{language.value}.npy"))


@dataclass(frozen=True, eq=False)
class SifReader:
    """Ridge on the English SIF embedding; scores English speeches directly, French ones through the rotation."""

    columns = ("M_V", "M_A")
    vectors: dict[Language, Vectors]
    rotation: np.ndarray
    coef: dict[Axis, np.ndarray]
    intercept: dict[Axis, np.ndarray]

    @cached_property
    def embeddings(self) -> dict[Language, Embedding]:
        """English unit vectors, and French unit vectors rotated onto the English space."""
        return {
            Language.ENGLISH: self.vectors[Language.ENGLISH].embedding(),
            Language.FRENCH: self.vectors[Language.FRENCH].embedding(self.rotation),
        }

    def score(self, speeches: pd.DataFrame) -> pd.DataFrame:
        """M_V and M_A of each speech's `text_spoken`, read with its own language's vectors."""
        texts, language = speeches["text_spoken"].to_numpy(object), languages(speeches["source"])
        values = {a: np.full(len(speeches), np.nan) for a in Axis}
        for lang, embedding in self.embeddings.items():
            rows = language == lang
            x = embedding.embed(texts[rows])
            for a in Axis:
                values[a][rows] = x @ self.coef[a] + self.intercept[a]
        return pd.DataFrame({f"M_{a.value}": values[a] for a in Axis}, index=speeches.index)

    def save(self, folder: Path) -> None:
        """Both languages' vectors and vocabularies, rotation.npy, ridge.npz and reader.json."""
        folder.mkdir(parents=True, exist_ok=True)
        for lang, vectors in self.vectors.items():
            vectors.save(folder, lang)
        np.save(folder / "rotation.npy", self.rotation)
        np.savez(
            folder / "ridge.npz",
            **{f"coef_{a.value}": self.coef[a] for a in Axis},
            **{f"intercept_{a.value}": self.intercept[a] for a in Axis},
        )
        write_manifest(folder, self)

    @classmethod
    def load(cls, folder: Path) -> Self:
        """The reader saved in `folder`."""
        with np.load(folder / "ridge.npz") as ridge:
            coef = {a: ridge[f"coef_{a.value}"] for a in Axis}
            intercept = {a: ridge[f"intercept_{a.value}"] for a in Axis}
        vectors = {lang: Vectors.load(folder, lang) for lang in Language}
        return cls(vectors, np.load(folder / "rotation.npy"), coef, intercept)


@dataclass(frozen=True, eq=False)
class AxesReader:
    """Each language's word scores on its valence and arousal seed axes, with the vocabulary's SIF weights."""

    columns = ("T3_V", "T3_A")
    vocabularies: dict[Language, Vocabulary]
    axes: dict[Language, dict[Axis, np.ndarray]]

    def score(self, speeches: pd.DataFrame) -> pd.DataFrame:
        """T3_V and T3_A of each speech's `text_spoken`; NaN for a speech with no in-vocabulary word."""
        texts, language = speeches["text_spoken"].to_numpy(object), languages(speeches["source"])
        values = {a: np.full(len(speeches), np.nan) for a in Axis}
        for lang, vocabulary in self.vocabularies.items():
            sif, rows = vocabulary.sif, np.flatnonzero(language == lang)
            for i, words in zip(rows, tokens(texts[rows])):
                k = vocabulary.positions(words)
                if k:
                    for a in Axis:
                        values[a][i] = np.dot(self.axes[lang][a][k], sif[k]) / sif[k].sum()
        return pd.DataFrame({f"T3_{a.value}": values[a] for a in Axis}, index=speeches.index)

    def save(self, folder: Path) -> None:
        """Per language vocabulary_{lang}.json and axes_{lang}.npz (V, A word scores), and reader.json."""
        folder.mkdir(parents=True, exist_ok=True)
        for lang, vocabulary in self.vocabularies.items():
            vocabulary.save(folder / f"vocabulary_{lang.value}.json")
            np.savez(folder / f"axes_{lang.value}.npz", **{a.value: self.axes[lang][a] for a in Axis})
        write_manifest(folder, self)

    @classmethod
    def load(cls, folder: Path) -> Self:
        """The reader saved in `folder`."""
        vocabularies = {lang: Vocabulary.load(folder / f"vocabulary_{lang.value}.json") for lang in Language}
        axes = {}
        for lang in Language:
            with np.load(folder / f"axes_{lang.value}.npz") as data:
                axes[lang] = {a: data[a.value] for a in Axis}
        return cls(vocabularies, axes)


def train_vectors(fit: pd.DataFrame) -> dict[Language, Vectors]:
    """Skip-gram word2vec per language on fit (`text_spoken`, `source`, `validation_group_key`, in fit's row order).

    Only the first speech of each validation group enters the corpus, so a repeated text counts once.
    """
    from gensim.models import Word2Vec

    first = ~fit["validation_group_key"].duplicated().to_numpy()
    language, texts = languages(fit["source"]), fit["text_spoken"].to_numpy(object)
    return {
        lang: Vectors.of(Word2Vec(tokens(texts[first & (language == lang)]), **asdict(Skipgram())).wv)
        for lang in Language
    }


def train_axes(vectors: dict[Language, Vectors]) -> AxesReader:
    """Each language's seed axes: unit centroid of the positive minus the negative seeds, word projections centred."""
    axes: dict[Language, dict[Axis, np.ndarray]] = {}
    for lang, v in vectors.items():
        unit = v.unit_vectors()
        axes[lang] = {}
        for a, seeds in SEED_WORDS[lang].items():
            centroids = [unit[v.vocabulary.positions(words.split())].mean(0) for words in seeds]
            direction = (centroids[0] - centroids[1]) / np.linalg.norm(centroids[0] - centroids[1])
            projection = unit @ direction
            axes[lang][a] = projection - projection.mean()
    return AxesReader({lang: v.vocabulary for lang, v in vectors.items()}, axes)


def anchors(english: Vocabulary, french: Vocabulary, translations: pd.DataFrame) -> list[tuple[str, str]]:
    """The Procrustes map's (English, French) pairs: dictionary pairs first, then shared frequent tokens.

    Dictionary pairs: `ratings.nrc_translations` rows with both words in the vocabularies, file order and repeats kept.
    Shared tokens: identical words of three letters or more seen 50 times in each language (names, numbers, cognates).
    """
    known = translations[translations.english.isin(list(english.index)) & translations.french.isin(list(french.index))]
    pairs = list(zip(known.english, known.french))
    seen = set(pairs)
    frequent = [
        w
        for w in sorted(set(english.index) & set(french.index))
        if len(w) > 2
        and english.counts[english.index[w]] >= SHARED_MIN_COUNT
        and french.counts[french.index[w]] >= SHARED_MIN_COUNT
    ]
    return pairs + [(w, w) for w in frequent if (w, w) not in seen]


def procrustes(english: Vectors, french: Vectors, pairs: list[tuple[str, str]]) -> np.ndarray:
    """The orthogonal map R minimising |F R - E| over the pairs' unit vectors: U V^T from the SVD of F^T E."""
    french_rows = french.unit_vectors()[french.vocabulary.positions(word for _, word in pairs)]
    english_rows = english.unit_vectors()[english.vocabulary.positions(word for word, _ in pairs)]
    u, _, vt = np.linalg.svd(french_rows.T @ english_rows)
    return u @ vt


def train_sif(vectors: dict[Language, Vectors], rated: pd.DataFrame, translations: pd.DataFrame) -> SifReader:
    """Fit the French-to-English map on NRC translations, and a ridge (alpha 1) on the rated texts' English embedding.

    `rated` is `ratings.human_training` (`text`, z-scored `V` and `A`), `translations` `ratings.nrc_translations`.
    """
    english, french = vectors[Language.ENGLISH], vectors[Language.FRENCH]
    rotation = procrustes(english, french, anchors(english.vocabulary, french.vocabulary, translations))
    x = english.embedding().embed(rated["text"].to_numpy(object))
    ridges = {a: Ridge(alpha=SIF_ALPHA).fit(x, rated[a.value]) for a in Axis}
    return SifReader(
        vectors,
        rotation,
        {a: r.coef_ for a, r in ridges.items()},
        {a: np.asarray(r.intercept_, r.coef_.dtype) for a, r in ridges.items()},
    )
