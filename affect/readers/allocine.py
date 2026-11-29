"""AV_V: the polarity of a French speech as read by a classifier of Allociné movie reviews; English rows are NaN.

Allociné (Blard 2020): 200,000 French reviews, each labelled by its author's own star rating (MIT licence). Word 1-2
and char_wb 2-5 sublinear TF-IDF feed a logistic regression whose decision function is the score; C is chosen among
0.3, 1 and 3 on the corpus's own validation split, never on a speech. Port of the legacy allocine.Polarity, saved as
plain files: each vectoriser's vocabulary (JSON) and idf (.npy), the coefficients (.npz), settings.json.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Self

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from affect.core import Language, read_json, write_json
from affect.readers import one_language_scores, write_manifest
from affect.readers.ridge import Tfidf

WORD = Tfidf("word", (1, 2), min_df=3, max_features=300_000)
CHAR = Tfidf("char_wb", (2, 5), min_df=5, max_features=300_000)
CHOICES = (0.3, 1.0, 3.0)  # C values tried, in this order; the first best validation accuracy wins
MAX_ITER = 2000
SPLITS = ("train", "validation", "test")  # the corpus's own splits, files <split>.parquet with review and label


@dataclass(frozen=True, eq=False)
class AllocineReader:
    """The two fitted vectorisers and the logistic regression's coefficients; scores French speeches only."""

    columns = ("AV_V",)
    word: TfidfVectorizer
    char: TfidfVectorizer
    coef: np.ndarray  # (1, word features + char features)
    intercept: np.ndarray  # (1,)
    selection: dict[str, float]  # C and the accuracies that chose it, kept beside the coefficients

    def polarity(self, texts: list[str]) -> np.ndarray:
        """The decision function per text: positive reads as a favourable review (scikit-learn's own formula)."""
        return (features(self.word, self.char, texts) @ self.coef.T + self.intercept).ravel()

    def score(self, speeches: pd.DataFrame) -> pd.DataFrame:
        """AV_V of each French speech's `text_spoken`; NaN on English rows."""

        def polarities(french: pd.DataFrame) -> np.ndarray:
            return self.polarity(french["text_spoken"].tolist())[:, None]

        return one_language_scores(speeches, Language.FRENCH, self.columns, polarities)

    def save(self, folder: Path) -> None:
        """{word,char}_vocabulary.json and _idf.npy, coefficients.npz, settings.json, then reader.json."""
        folder.mkdir(parents=True, exist_ok=True)
        settings: dict[str, object] = {"selection": self.selection}
        for name, vectorizer in (("word", self.word), ("char", self.char)):
            settings[name] = asdict(Tfidf.of(vectorizer))
            write_json(folder / f"{name}_vocabulary.json", {t: int(i) for t, i in vectorizer.vocabulary_.items()})
            np.save(folder / f"{name}_idf.npy", vectorizer.idf_)
        np.savez(folder / "coefficients.npz", coef=self.coef, intercept=self.intercept)
        write_json(folder / "settings.json", settings)
        write_manifest(folder, self)

    @classmethod
    def load(cls, folder: Path) -> Self:
        """The reader saved in `folder`."""
        settings = read_json(folder / "settings.json")
        word, char = (_vectorizer(folder, name, settings[name]) for name in ("word", "char"))
        with np.load(folder / "coefficients.npz") as saved:
            coef, intercept = saved["coef"], saved["intercept"]
        return cls(word, char, coef, intercept, settings["selection"])


def features(word: TfidfVectorizer, char: TfidfVectorizer, texts: list[str]) -> sp.csr_matrix:
    """Word then character TF-IDF of the texts, side by side, as the regression reads them."""
    return sp.hstack([word.transform(texts), char.transform(texts)]).tocsr()


def _vectorizer(folder: Path, name: str, settings: dict[str, object]) -> TfidfVectorizer:
    """The saved vectoriser `name`: its settings, its fixed vocabulary (JSON) and its idf (.npy)."""
    tfidf = Tfidf(**(settings | {"ngram_range": tuple(settings["ngram_range"])}))
    vectorizer = tfidf.vectorizer(read_json(folder / f"{name}_vocabulary.json"))
    vectorizer.idf_ = np.load(folder / f"{name}_idf.npy")
    return vectorizer


def fit(texts: list[str], labels: np.ndarray, c: float) -> AllocineReader:
    """Both vectorisers and the logistic regression at C = `c`, fitted on the given reviews."""
    word, char = WORD.vectorizer().fit(texts), CHAR.vectorizer().fit(texts)
    model = LogisticRegression(C=c, max_iter=MAX_ITER).fit(features(word, char, texts), labels)
    return AllocineReader(word, char, model.coef_, model.intercept_, {"C": c})


def accuracy(reader: AllocineReader, reviews: pd.DataFrame) -> float:
    """Share of reviews whose polarity sign matches the author's label (1 positive, 0 negative)."""
    return float(((reader.polarity(reviews.review.tolist()) > 0) == reviews.label.to_numpy()).mean())


def train(folder: Path) -> AllocineReader:
    """Fits one reader per C on the train split, keeps the best on validation, reports test; `folder` holds SPLITS.

    Every number is fit on the train split alone; validation only chooses C and test is only reported.
    """
    reviews = {split: pd.read_parquet(folder / f"{split}.parquet") for split in SPLITS}
    texts, labels = reviews["train"].review.tolist(), reviews["train"].label.to_numpy()
    best, best_accuracy = None, -np.inf
    for c in CHOICES:
        reader = fit(texts, labels, c)
        found = accuracy(reader, reviews["validation"])
        print(f"[allocine] C {c} validation accuracy {found:.4f}", flush=True)
        if found > best_accuracy:
            best, best_accuracy = reader, found
    assert best is not None
    test = accuracy(best, reviews["test"])
    print(f"[allocine] chosen C {best.selection['C']} test accuracy {test:.4f}", flush=True)
    selection = {"C": best.selection["C"], "validation_accuracy": best_accuracy, "test_accuracy": test}
    return AllocineReader(best.word, best.char, best.coef, best.intercept, selection)
