"""Public human ratings and word norms, loaded from the public datasets folder exactly as the legacy loaders did.

A rated set is a frame with `text`, the axis columns `V` and `A` (the `core.Axis` values, NaN where a set does not rate
that axis), `corpus` (a `Corpus` value) and the columns its recipes split on. Its targets are z-scored within the set,
on the rows the legacy loader used. Word norms are frames indexed by word, with `V` and `A` on [0, 1].
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path

import numpy as np
import pandas as pd

from affect.core import SEED, Language

FRENCH_NRC = Path("nrc", "NRC-VAD-Lexicon", "OneFilePerLanguage", "French-NRC-VAD-Lexicon.txt")
ENGLISH_NRC = Path("nrc", "NRC-VAD-Lexicon-v2.1", "Unigrams", "unigrams-NRC-VAD-Lexicon-v2.1.txt")
PARLASENT_LEVELS = {"Negative": 0, "M_Negative": 1, "N_Neutral": 2, "P_Neutral": 3, "M_Positive": 4, "Positive": 5}
PARLASENT_TEST_LEVELS = {"Negative": -1, "Neutral": 0, "Positive": 1}
CODERS = {"V": "Sent", "A": "Act"}  # Cochrane's text coders' columns t{1,2,3}{Sent,Act}Avg per axis


class Corpus(StrEnum):
    """The rated set a row comes from; the legacy recipes group, weight and z-score by it."""

    EMOBANK = "emobank"
    FACEBOOK = "facebook"
    COCHRANE = "cochrane"
    PARLASENT = "parlasent"
    IDEST = "idest"
    TWEETS = "tweets"


def z_scores(values: pd.Series) -> pd.Series:
    """Pandas z (sample sd, NaN skipped), the scale of every legacy loader but IDEST's and the tweets'."""
    return (values - values.mean()) / values.std()


def _population_z_scores(values: np.ndarray) -> np.ndarray:
    """NumPy z (population sd, NaN skipped), the scale of IDEST's and the tweets' legacy loaders."""
    return (values - np.nanmean(values)) / np.nanstd(values)


def human_sets(public: Path) -> pd.DataFrame:
    """EmoBank (its own `split`) and Facebook-VA (a fixed 30 % `test` by seed 2026), ratings mapped to [0, 1]."""
    eb = pd.read_csv(public / "emobank.csv").dropna(subset=["text"])
    eb = pd.DataFrame(
        {"text": eb.text, "V": (eb.V - 1) / 4, "A": (eb.A - 1) / 4, "corpus": Corpus.EMOBANK.value, "split": eb.split}
    )
    fb = pd.read_csv(public / "fb_va.csv")
    fb = pd.DataFrame(
        {
            "text": fb["Anonymized Message"].astype(str),
            "V": ((fb.Valence1 + fb.Valence2) / 2 - 1) / 8,
            "A": ((fb.Arousal1 + fb.Arousal2) / 2 - 1) / 8,
            "corpus": Corpus.FACEBOOK.value,
        }
    )
    fb["split"] = np.where(np.random.default_rng(SEED).random(len(fb)) < 0.3, "test", "train")
    return pd.concat([eb, fb], ignore_index=True)


def human_training(public: Path) -> pd.DataFrame:
    """The rows S, M and T2 train on: EmoBank train and dev, Facebook-VA's 70 %, each target z-scored per corpus."""
    sets = human_sets(public)
    rated = sets[sets.split != "test"].copy()
    rated["text"] = rated.text.fillna("")
    for axis in ("V", "A"):
        rated[axis] = rated.groupby("corpus")[axis].transform(z_scores)
    return rated.reset_index(drop=True)


def _cochrane_coded(public: Path) -> pd.DataFrame:
    """Cochrane's 1,020 snippets, the text coders' mean, a fixed 20 % `held` per French flag, z on the other 80 %."""
    folder = public / "cochrane"
    texts = pd.read_csv(folder / "hansardExtractedVideoTranscripts.csv", encoding="utf-8-sig")
    coding = pd.read_csv(folder / "fullCodingData.csv", index_col=0)
    co = texts[["ID_main", "Speaker", "French", "english", "floor", "Date"]].merge(
        coding, left_on="ID_main", right_on="Video", how="inner"
    )
    for axis, coder in CODERS.items():
        co[f"text_{axis}"] = co[[f"t{i}{coder}Avg" for i in (1, 2, 3)]].mean(axis=1)
    co["english"] = co.english.fillna("").astype(str)
    co["floor"] = co.floor.fillna("").astype(str)
    co = co.reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    held = np.zeros(len(co), bool)
    for flag in (0, 1):
        rows = np.flatnonzero(co.French.values == flag)
        held[rng.choice(rows, round(0.2 * len(rows)), replace=False)] = True
    co["held"] = held
    for axis in CODERS:
        co[f"z_{axis}"] = (co[f"text_{axis}"] - co[f"text_{axis}"][~held].mean()) / co[f"text_{axis}"][~held].std()
    return co


def cochrane(public: Path, language: Language, aligned: bool = False) -> pd.DataFrame:
    """Every Cochrane snippet readable in `language`, with `speaker`, `native` and `held` (train on `~held`).

    English: every snippet's English text. French: the French speakers' originals (`floor`), and with `aligned` the
    English speakers' snippets in the official French Hansard (`cochrane_fr_aligned.csv`, confidence 0.5 or more).
    """
    co = _cochrane_coded(public)
    text = co.english.values
    if language == Language.FRENCH:
        text = np.where(co.French.values == 1, co.floor.values, None)
        if aligned:
            hansard = pd.read_csv(public / "cochrane" / "cochrane_fr_aligned.csv")
            hansard = hansard[hansard.confidence >= 0.5].drop_duplicates("ID_main").set_index("ID_main").french
            text = np.where(co.French.values == 1, co.floor.values, hansard.reindex(co.ID_main.values).values)
        keep = pd.notna(text) & (pd.Series(text).astype(str).str.strip() != "").values
        co, text = co[keep], text[keep]
    native = (co.French.values == 1) == (language == Language.FRENCH)
    return pd.DataFrame(
        {
            "text": text,
            "V": co.z_V.values,
            "A": co.z_A.values,
            "corpus": Corpus.COCHRANE.value,
            "speaker": co.Speaker.values,
            "native": native,
            "held": co.held.values,
        }
    )


def parlasent(public: Path) -> pd.DataFrame:
    """ParlaSent EN train: UK parliament sentences, the six reconciled levels 0..5 z-scored; valence only."""
    return _parlasent(public / "parlasent" / "ParlaSent_EN.jsonl", "reconciliation", PARLASENT_LEVELS)


def parlasent_test(public: Path) -> pd.DataFrame:
    """ParlaSent EN test, a held-out validator: three levels (-1, 0, 1) z-scored; valence only."""
    return _parlasent(public / "parlasent" / "ParlaSent_EN_test.jsonl", "label", PARLASENT_TEST_LEVELS)


def _parlasent(path: Path, column: str, levels: dict[str, int]) -> pd.DataFrame:
    """One ParlaSent file's sentences, `column`'s labels mapped to `levels` and z-scored as valence."""
    d = pd.read_json(path, lines=True)
    v = d[column].map(levels).astype(float)
    return pd.DataFrame(
        {"text": d.sentence.astype(str), "V": z_scores(v), "A": np.nan, "corpus": Corpus.PARLASENT.value}
    )


def idest(public: Path, language: Language) -> pd.DataFrame:
    """Every IDEST story in `language`: the English translations or the French originals, with that language's ratings.

    Each axis z-scored with np.nanmean and np.nanstd over the rated stories (r2_lodo's loader); an unrated story is NaN.
    """
    d = pd.read_csv(public / "idest" / "IDEST_Database.csv", sep=";", encoding="latin-1", decimal=",")
    if language == Language.FRENCH:
        d = d[d.language == "French"]
        text, suffix = d.text.fillna(""), "original"
    else:
        text, suffix = d.text_english.fillna("").str.replace("\x92", "'"), "English"
    rated = pd.DataFrame({"text": text.astype(str)})
    for axis, name in (("V", "valence"), ("A", "arousal")):  # mixed decimal marks: commas read as points
        v = pd.to_numeric(d[f"{name}_mean_{suffix}"].astype(str).str.replace(",", "."), errors="coerce").to_numpy(float)
        rated[axis] = _population_z_scores(v)
    return rated.reset_index(drop=True).assign(corpus=Corpus.IDEST.value)


def french_tweets(public: Path) -> pd.DataFrame:
    """SemEval 2017 French tweets (cardiffnlp), train and validation: labels 0..2 minus 1, z-scored; valence only."""
    tweets = pd.concat(
        [pd.read_parquet(public / "tweet_fr" / f"{s}.parquet") for s in ("train", "validation")], ignore_index=True
    )
    v = tweets.label.values.astype(float) - 1
    return pd.DataFrame(
        {"text": tweets.text.values, "V": _population_z_scores(v), "A": np.nan, "corpus": Corpus.TWEETS.value}
    )


def nrc_vad(public: Path, language: Language) -> pd.DataFrame:
    """NRC VAD by word: English v2.1 mapped from [-1, 1] to [0, 1], or the French v1 translations' one-word terms."""
    if language == Language.ENGLISH:
        d = pd.read_csv(public / ENGLISH_NRC, sep="\t", keep_default_na=False)
        d["V"], d["A"] = (d.valence + 1) / 2, (d.arousal + 1) / 2
        return d.groupby("term")[["V", "A"]].mean()
    d = pd.read_csv(public / FRENCH_NRC, sep="\t", keep_default_na=False)
    d = d.rename(columns={"Valence": "V", "Arousal": "A"})
    d["term"] = d["French Word"].str.lower()
    return d[~d.term.str.contains(" ")].groupby("term")[["V", "A"]].mean()


def nrc_translations(public: Path) -> pd.DataFrame:
    """The Procrustes map's dictionary: NRC's English words and their one-word French v1 translations, lowercased.

    Columns `english` and `french`, in file order with repeats kept, as the legacy pairs were drawn.
    """
    d = pd.read_csv(public / FRENCH_NRC, sep="\t", keep_default_na=False)
    d = pd.DataFrame({"english": d["English Word"].str.lower(), "french": d["French Word"].str.lower()})
    return d[~d.french.str.contains(" ")].reset_index(drop=True)


def _french_sources(public: Path) -> list[tuple[pd.Series, pd.Series, pd.Series]]:
    """Word, valence and arousal of EMONORM, FAN, EMA and FEEL, each on its own scale."""
    e = pd.read_csv(public / "emonorm" / "emonorm_fr_parsed.csv")
    f = pd.read_excel(public / "fan" / "fan_MOESM2.xlsx", sheet_name="norme", header=None).iloc[3:]
    m = pd.read_excel(public / "ema" / "ema_mmc1.xlsx")
    g = pd.read_csv(public / "feel" / "feel_sheet.csv")
    return [
        (e.word, e.valence, e.arousal),
        (f[0], pd.to_numeric(f[4], errors="coerce"), pd.to_numeric(f[6], errors="coerce")),
        (m.Mots, m.Valence, m.Arousal),
        (g.word, g.val_g, g.aro_g),
    ]


def french_norms(public: Path) -> pd.DataFrame:
    """Native French norms merged: each source z-scored within itself, averaged per one-word entry, 0.5 + 0.15 z."""
    parts = []
    for word, valence, arousal in _french_sources(public):
        d = pd.DataFrame(
            {
                "word": word.astype(str).str.strip().str.lower(),
                "V": pd.to_numeric(valence, errors="coerce"),
                "A": pd.to_numeric(arousal, errors="coerce"),
            }
        )
        parts.append(d.assign(V=z_scores(d.V), A=z_scores(d.A)))
    merged = pd.concat(parts)
    merged = merged[~merged.word.str.contains(" ")]
    return 0.5 + 0.15 * merged.groupby("word")[["V", "A"]].mean()
