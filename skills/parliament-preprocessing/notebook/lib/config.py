"""The run configuration: the raw data (HICKATHON_DATA), the database (HICKATHON_DB), the work files (HICKATHON_WORK)
and the rules every step shares."""

import os
from dataclasses import dataclass, fields
from datetime import date, timedelta
from enum import StrEnum
from pathlib import Path

from . import text_rules
from .db import sql_list

ROOT = Path(os.environ.get("HICKATHON_DATA", "~/Downloads/hackathon")).expanduser()
DATABASE = Path(os.environ.get("HICKATHON_DB", ROOT / "clean.duckdb")).expanduser()
# The rebuildable work files stay out of the raw folder, which other jobs read, unless HICKATHON_WORK points there.
WORK = Path(os.environ.get("HICKATHON_WORK", "~/.cache/hickathon")).expanduser()
SPLITS = WORK / "splits"
PARQUET = WORK / "parquet"
PROCEDURAL = WORK / "procedural"
TEMPLATE = ROOT / "y_test_zero.csv"
FEATURE_DICTIONARY = ROOT / "Features_dictionary_EN_FR.xlsx"
THEME_DICTIONARY = ROOT / "dictionnaire_thematiques_parlement.xlsx"
SPEECH = {"x_train_final.csv": "train", "x_test_final.csv": "test", "x_Italia.csv": "italia"}
INPUTS = {
    **SPEECH,
    TEMPLATE.name: "template",
    "sample_x_test.csv": "sample",
    FEATURE_DICTIONARY.name: "feature_dictionary",
    THEME_DICTIONARY.name: "theme_dictionary",
}
PROCEDURAL_FLAGS = {
    "x_train_final.csv": "flags_train.parquet",
    "x_test_final.csv": "flags_test.parquet",
    "x_Italia.csv": "flags_italia.parquet",
}
HOLDOUT_FROM = {  # skill section 11: holdout_time is each chamber's latest period, from this day on
    "assemblee": "2023-01-01",
    "us_congress": "2023-01-01",
    "senat": "2024-01-01",
    "uk_commons": "2018-01-01",
    "italia": "2021-01-01",
}
DEV_SALT = "hickathon7"  # dev is hash(key || DEV_SALT) % 10 = 0 among the rows before the holdout


class Split(StrEnum):
    FIT = "fit"
    DEV = "dev"
    HOLDOUT_TIME = "holdout_time"
    TEST = "test"


@dataclass(frozen=True)
class Window:
    """A date window, its first day in and its first day out."""

    start: str
    end: str

    def contains(self, column: str) -> str:
        return f"{column} >= DATE '{self.start}' AND {column} < DATE '{self.end}'"

    @property
    def last_day(self) -> str:
        return (date.fromisoformat(self.end) - timedelta(days=1)).isoformat()

    def __str__(self) -> str:
        return f"{self.start} <= date_parsed < {self.end}"


def split_is(*splits: Split) -> str:
    """Condition on a table carrying the split column."""
    return f"split IN {sql_list(splits)}"


def record_in(*splits: Split) -> str:
    """Condition on a table keyed by record_key, through speech_split."""
    return f"record_key IN (SELECT record_key FROM speech_split WHERE {split_is(*splits)})"


ANALYSIS_WINDOW = Window("2008-01-01", "2020-01-01")
RESEARCH_SPLITS = (Split.FIT, Split.HOLDOUT_TIME)  # skill « Data discipline »: research never reads dev nor the test
RESEARCH = split_is(*RESEARCH_SPLITS)
RESEARCH_ROW = record_in(*RESEARCH_SPLITS)
FIT_ROW = record_in(Split.FIT)  # a model decision reads fit alone


@dataclass(frozen=True)
class RunConfig:
    """What run_config records of this build's configuration."""

    database: Path = DATABASE
    work: Path = WORK
    analysis_window: Window = ANALYSIS_WINDOW
    research_rows: str = RESEARCH
    procedural_flags: str = ", ".join(PROCEDURAL_FLAGS.values())
    holdout_from: str = ", ".join(f"{source} {day}" for source, day in HOLDOUT_FROM.items())
    dev_salt: str = DEV_SALT
    video_pattern: str = text_rules.VIDEO
    video_parenthesized_pattern: str = text_rules.VIDEO_PAREN

    def items(self) -> dict[str, str]:
        return {f.name: str(getattr(self, f.name)) for f in fields(self)}
