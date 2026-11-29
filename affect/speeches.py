"""The clean speech frame every reader reads: the official raw CSV for inference, or clean.duckdb's views for training.

Both paths give one row per speech and the same columns, in this order:
- id (int64), source (the chamber), date_parsed, validation_group_key (SHA-256 of the text's grouping form);
- procedural_category (the team's detector), text_spoken (the words said, stage directions and speaker prefix cut,
  "" when nothing is left), is_video_placeholder, stage_only, has_no_letters;
- the supplied measures (214 in this release) as float32, in file order, every nrc_ and ctx_ measure except the five
  unmasked ones set to NaN on a row where no NRC word matched;
- engineered: nrc_no_hits, words (the word count), chamber (its code in core.Chamber order), lang_fr, category (its
  code in the detector's category order).
The rules are the preprocessing skill's (skills/parliament-preprocessing), imported, never copied: normalization, stage
directions and speaker prefix (lib.text_rules), the procedural detector (lib.procedural), the NRC masks (lib.features),
the date rule and the raw parse (lib.inputs). Every step reads one row alone: a row's clean form never depends on its
batch.
"""

from __future__ import annotations

import re
from enum import StrEnum
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from affect import paths
from affect.core import Chamber, Language

# isort: split
from lib import features, inputs, procedural  # the skill's package, on the import path once affect.paths is imported
from lib import text_rules as T

VIDEO = tuple(re.compile(rx, re.IGNORECASE) for rx in (T.VIDEO, T.VIDEO_PAREN))
LETTER = re.compile(T.LETTER)
TEXTS = (
    "validation_group_key",
    "procedural_category",
    "text_spoken",
    "is_video_placeholder",
    "stage_only",
    "has_no_letters",
)
META = ("id", "source", "date_parsed", *TEXTS)
FIRST_MEASURE = "log_n_characters"  # a model view's supplied measures run from this column to its last


class Split(StrEnum):
    """The team's splits a training step reads (skill section 11), each one view of clean.duckdb."""

    FIT = "fit"
    DEV = "dev"
    UNSEEN = "unseen"  # dev_unseen: the selection set
    TEST = "test"  # the official test inputs, in their file order
    HOLDOUT = "holdout"  # holdout_time

    @property
    def view(self) -> str:
        """The view of clean.duckdb holding the split's rows."""
        views = {Split.UNSEEN: "model_dev_unseen", Split.HOLDOUT: "holdout_time"}
        return views.get(self, f"model_{self.value}")


def from_csv(path: Path) -> pd.DataFrame:
    """The clean frame of a raw CSV in the official test format, rows in file order (legacy clean.read, engineered)."""
    raw, measures = _parse(path)
    rows = [_clean(text, source) for text, source in zip(raw.clean_text.to_numpy(), raw.source.to_numpy())]
    frame = pd.DataFrame(rows, columns=list(TEXTS))
    frame.insert(0, "date_parsed", raw.date_parsed.to_numpy())
    frame.insert(0, "source", raw.source.to_numpy())
    frame.insert(0, "id", raw.id.to_numpy())
    return _engineer(pd.concat([frame, _masked(raw[measures])], axis=1))


def load_split(split: Split) -> pd.DataFrame:
    """Every row of one split as the clean frame, in raw file order (legacy data.load, engineered).

    Legacy data.load kept the order DuckDB returned (test aside); ordering by row_index_raw makes every split's order,
    hence the seeded draws on it, reproducible from clean.duckdb alone.
    """
    with duckdb.connect(str(paths.DATABASE), read_only=True) as con:
        columns = [r[0] for r in con.execute(f"DESCRIBE {Split.FIT.view}").fetchall()]
        measures = columns[columns.index(FIRST_MEASURE) :]
        select = ", ".join(f'"{c}"' for c in (*META, *measures))
        raw = con.execute(f"SELECT {select} FROM {split.view} ORDER BY row_index_raw").df()
    return _engineer(pd.concat([raw[list(META)], _masked(raw[measures])], axis=1))


def _parse(path: Path) -> tuple[pd.DataFrame, list[str]]:
    """Identity as text and every measure TRY_CAST to DOUBLE, file order kept: the notebook's parse of speech_raw."""
    literal = str(path).replace("'", "''")
    source = (
        f"read_csv('{literal}', all_varchar = true, header = true, nullstr = '{inputs.NEVER_NULL}', "
        "allow_quoted_nulls = false)"
    )
    with duckdb.connect() as con:
        columns = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM {source}").fetchall()]
        measures = [c for c in columns if c not in inputs.IDENTITY]
        casts = ", ".join(f'TRY_CAST("{c}" AS DOUBLE) AS "{c}"' for c in measures)
        dated = inputs.DATE_RULE.format(c="date")
        raw = con.execute(f"""SELECT CAST(id AS BIGINT) AS id, source, clean_text,
            CASE WHEN {dated} THEN strptime(date, '%Y-%m-%d') END AS date_parsed, {casts} FROM {source}""").df()
    return raw, measures


def _clean(raw: str, source: str) -> tuple[str, str, str, bool, bool, bool]:
    """One row's TEXTS columns, in the notebook's order of steps; the detector reads the raw text, as the notebook's."""
    text = T.normalize(raw)[0]
    found, cut = T.stage_directions(text)
    spoken = T.speaker(cut, source).text_body
    return (
        T.digest(T.group_text(text)),
        procedural.rules.classify(raw, source).category.value,
        spoken,
        any(v.fullmatch(text) for v in VIDEO),
        bool(found) and not LETTER.search(spoken),
        not LETTER.search(text),
    )


def _masked(measures: pd.DataFrame) -> pd.DataFrame:
    """The measures as float32, each masked one NaN on a row with no NRC hit: the model views' rule."""
    nohit = measures["nrc_hit_count_log"].to_numpy() == 0
    masked = {
        c: np.where(nohit, np.nan, measures[c].to_numpy()) if _is_masked(c) else measures[c].to_numpy()
        for c in measures.columns
    }
    return pd.DataFrame(masked, index=measures.index).astype(np.float32)


def _is_masked(column: str) -> bool:
    """Whether a measure is an NRC one (every nrc_ and ctx_ column) other than the five left unmasked."""
    return column.startswith(("nrc_", "ctx_")) and column not in features.NRC_UNMASKED


def _engineer(frame: pd.DataFrame) -> pd.DataFrame:
    """Adds nrc_no_hits, words, chamber, lang_fr and category; a missing text_spoken becomes "" (data.engineer)."""
    french = [c.value for c in Chamber if c.language == Language.FRENCH]
    frame["nrc_no_hits"] = (frame.nrc_hit_count_log.to_numpy() == 0).astype(np.float32)
    frame["words"] = np.expm1(frame.log_n_words.to_numpy()).round().astype(np.float32)
    frame["chamber"] = pd.Categorical(frame.source, categories=[c.value for c in Chamber]).codes.astype(np.int8)
    frame["lang_fr"] = frame.source.isin(french).astype(np.float32)
    categories = pd.Categorical(frame.procedural_category, categories=procedural.CATEGORIES)
    frame["category"] = categories.codes.astype(np.int8)
    frame["text_spoken"] = frame.text_spoken.fillna("")
    return frame
